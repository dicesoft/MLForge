"""Rich-based training progress callback for TRL/Transformers."""

from __future__ import annotations

import time
from typing import Any

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from forgeml.cli.console import console

_SPARK_CHARS = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"


def _sparkline(values: list[float], width: int = 20) -> str:
    """Build a sparkline string from a list of floats.

    Args:
        values: Numeric values to visualise.
        width: Maximum number of characters in the sparkline.

    Returns:
        A string of Unicode block characters representing the trend.
    """
    if not values:
        return ""

    # Take the last `width` values
    vals = values[-width:]
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi != lo else 1.0
    idx_max = len(_SPARK_CHARS) - 1
    return "".join(_SPARK_CHARS[int((v - lo) / span * idx_max)] for v in vals)


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds to a human-readable string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, mins = divmod(minutes, 60)
    return f"{hours}h {mins:02d}m {secs:02d}s"


def _detect_lr_schedule(values: list[float]) -> str:
    """Detect the learning rate schedule shape from a history of values.

    Returns a human-readable label like 'cosine schedule', 'linear schedule', or 'constant'.
    """
    if len(values) < 2:
        return "unknown"

    first, last = values[0], values[-1]
    peak = max(values)
    peak_idx = values.index(peak)
    n = len(values)

    # Check if constant (all values roughly the same)
    if peak > 0 and (max(values) - min(values)) / peak < 0.05:
        return "constant"

    # Check for warmup phase: peak is not at the start
    has_warmup = peak_idx > 0 and peak_idx < n * 0.5

    # After the peak (or from start if no warmup), check decay shape
    decay_start = peak_idx if has_warmup else 0
    decay_vals = values[decay_start:]

    if len(decay_vals) >= 3:
        # Compare midpoint to linear interpolation to detect cosine vs linear
        mid_idx = len(decay_vals) // 2
        mid_actual = decay_vals[mid_idx]
        ratio = mid_idx / (len(decay_vals) - 1)
        mid_linear = decay_vals[0] + (decay_vals[-1] - decay_vals[0]) * ratio

        if decay_vals[0] > 0:
            deviation = (mid_actual - mid_linear) / decay_vals[0]
            # Cosine schedule has the midpoint higher than linear interpolation
            if deviation > 0.03:
                prefix = "warmup + " if has_warmup else ""
                return f"{prefix}cosine schedule"

    prefix = "warmup + " if has_warmup else ""

    # Check if mostly decaying
    if last < first * 0.5:
        return f"{prefix}linear schedule"

    return f"{prefix}decay schedule"


class RichProgressCallback(TrainerCallback):
    """A Transformers TrainerCallback that displays training progress with Rich.

    Shows a composite three-line TUI:
      1. Progress bar with step count, percentage, and ETA
      2. Metrics line (loss, entropy, grad_norm, lr, epoch)
      3. Sparkline loss trend
    """

    def __init__(
        self,
        total_steps: int,
        total_epochs: int,
        quiet: bool = False,
        log_file: str | None = None,
        run_id: str | None = None,
        hw_monitor: Any | None = None,
    ) -> None:
        self.total_steps = total_steps
        self.total_epochs = total_epochs
        self.quiet = quiet
        self.log_file = log_file
        self.run_id = run_id
        self._hw_monitor = hw_monitor
        self._progress: Progress | None = None
        self._live: Live | None = None
        self._task_id: Any = None
        self._start_time: float | None = None
        self._metrics: dict[str, Any] = {}
        self._loss_history: list[float] = []
        self._entropy_history: list[float] = []
        self._grad_norm_history: list[float] = []
        self._lr_history: list[float] = []
        self._metrics_text: Text = Text("")
        self._eval_metrics_text: Text = Text("")
        self._sparkline_text: Text = Text("")

    def _build_progress(self) -> Progress:
        """Build the Rich progress bar."""
        label = (
            f"[bold cyan]Training[/bold cyan] [dim]({self.run_id})[/dim]"
            if self.run_id
            else "[bold cyan]Training"
        )
        return Progress(
            SpinnerColumn(),
            TextColumn(label),
            BarColumn(complete_style="green", finished_style="green"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("({task.completed}/{task.total} steps)"),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        )

    def _build_display(self) -> Group:
        """Build the composite Rich renderable (progress + metrics + sparkline)."""
        renderables: list[Any] = []
        if self._progress is not None:
            renderables.append(self._progress)
        if self._metrics_text:
            renderables.append(self._metrics_text)
        if self._eval_metrics_text:
            renderables.append(self._eval_metrics_text)
        if self._sparkline_text:
            renderables.append(self._sparkline_text)
        if self._hw_monitor is not None:
            self._hw_monitor._maybe_sample()
            hw_panel = self._hw_monitor.get_panel()
            if hw_panel is not None:
                renderables.append(hw_panel)
        return Group(*renderables)

    # -- Trainer hooks ---------------------------------------------------------

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        # Create log file directory if needed
        if self.log_file:
            from pathlib import Path

            Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)

        self._start_time = time.time()
        self._progress = self._build_progress()
        self._task_id = self._progress.add_task("Training", total=self.total_steps)

        self._live = Live(
            self._build_display(),
            console=console,
            refresh_per_second=4,
            transient=False,
        )
        self._live.start()

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not self._progress or self._task_id is None:
            return

        self._progress.update(self._task_id, completed=state.global_step)

        if self._live:
            self._live.update(self._build_display())

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return

        self._metrics.update(logs)

        # --- Build training metrics text line (only when training keys present) ---
        _train_keys = ("loss", "entropy", "grad_norm", "learning_rate")
        has_train_metrics = any(k in logs for k in _train_keys)
        if has_train_metrics:
            parts: list[str] = []
            if "loss" in logs:
                parts.append(f"loss={logs['loss']:.4f}")
                self._loss_history.append(float(logs["loss"]))
            if "entropy" in logs:
                parts.append(f"entropy={logs['entropy']:.4f}")
                self._entropy_history.append(float(logs["entropy"]))
            if "grad_norm" in logs:
                parts.append(f"grad_norm={logs['grad_norm']:.4f}")
                self._grad_norm_history.append(float(logs["grad_norm"]))
            if "learning_rate" in logs:
                parts.append(f"lr={logs['learning_rate']:.2e}")
                self._lr_history.append(float(logs["learning_rate"]))
            if "epoch" in logs:
                parts.append(f"epoch={logs['epoch']:.2f}/{self.total_epochs}")

            if parts:
                self._metrics_text = Text("   " + " | ".join(parts), style="dim")

        # --- Build eval metrics text line ---
        eval_parts: list[str] = []
        if "eval_loss" in logs:
            eval_parts.append(f"eval_loss={logs['eval_loss']:.4f}")
        if "eval_accuracy" in logs:
            eval_parts.append(f"eval_acc={logs['eval_accuracy']:.1%}")
        if eval_parts:
            self._eval_metrics_text = Text("   [eval] " + " | ".join(eval_parts), style="bold cyan")

        # --- Build sparkline text ---
        spark_lines: list[str] = []
        if len(self._loss_history) >= 2:
            spark = _sparkline(self._loss_history)
            spark_lines.append(f"   Loss:      {spark} ({self._loss_history[-1]:.4f})")
        if len(self._entropy_history) >= 2:
            spark = _sparkline(self._entropy_history)
            spark_lines.append(f"   Entropy:   {spark} ({self._entropy_history[-1]:.4f})")
        if len(self._grad_norm_history) >= 2:
            spark = _sparkline(self._grad_norm_history)
            spark_lines.append(f"   Grad Norm: {spark} ({self._grad_norm_history[-1]:.4f})")
        if len(self._lr_history) >= 2:
            spark = _sparkline(self._lr_history)
            spark_lines.append(f"   LR:        {spark} ({self._lr_history[-1]:.2e})")
        if spark_lines:
            self._sparkline_text = Text("\n".join(spark_lines), style="dim")

        # Refresh live display
        if self._live:
            self._live.update(self._build_display())

        # Write to log file if specified
        if self.log_file:
            import json
            from datetime import datetime, timezone

            log_entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "step": state.global_step,
                "epoch": state.epoch,
                **logs,
            }

            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        # Update progress to 100% before stopping
        if self._progress and self._task_id is not None:
            self._progress.update(self._task_id, completed=self.total_steps)
            if self._live:
                self._live.update(self._build_display())

        if self._live:
            self._live.stop()
            self._live = None

        if not self.quiet:
            console.print()


class RichTrainingSummaryCallback(TrainerCallback):
    """Callback that displays a consolidated training summary panel at the end."""

    def __init__(self, run_id: str | None = None) -> None:
        self.run_id = run_id
        self._metrics: dict[str, Any] = {}
        self._loss_history: list[float] = []
        self._entropy_history: list[float] = []
        self._grad_norm_history: list[float] = []
        self._lr_history: list[float] = []
        self._eval_loss_history: list[float] = []
        self._eval_accuracy_history: list[float] = []
        self._start_time: float | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._start_time = time.time()

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs:
            self._metrics.update(logs)
            if "loss" in logs:
                self._loss_history.append(float(logs["loss"]))
            if "entropy" in logs:
                self._entropy_history.append(float(logs["entropy"]))
            if "grad_norm" in logs:
                self._grad_norm_history.append(float(logs["grad_norm"]))
            if "learning_rate" in logs:
                self._lr_history.append(float(logs["learning_rate"]))
            if "eval_loss" in logs:
                self._eval_loss_history.append(float(logs["eval_loss"]))
            if "eval_accuracy" in logs:
                self._eval_accuracy_history.append(float(logs["eval_accuracy"]))

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not self._metrics:
            return

        table = Table(show_header=True, header_style="bold", pad_edge=False)
        table.add_column("Metric", style="bold")
        table.add_column("Value")

        if self.run_id:
            table.add_row("Run ID", f"[cyan]{self.run_id}[/cyan]")

        # Duration
        if self._start_time:
            duration = time.time() - self._start_time
            table.add_row("Duration", _format_duration(duration))

        # Steps
        if state.global_step:
            table.add_row("Steps", str(state.global_step))

        # Epochs
        if "epoch" in self._metrics:
            table.add_row("Epochs", f"{self._metrics['epoch']:.1f}")

        # Avg Training Loss (from train_output.training_loss via on_log)
        if "train_loss" in self._metrics:
            table.add_row("Avg Training Loss", f"{self._metrics['train_loss']:.4f}")

        # Final Step Loss (last logged step loss)
        if self._loss_history:
            table.add_row("Final Step Loss", f"{self._loss_history[-1]:.4f}")

        # Loss Trend sparkline with percentage change
        if len(self._loss_history) >= 2:
            spark = _sparkline(self._loss_history)
            first_loss = self._loss_history[0]
            last_loss = self._loss_history[-1]
            if first_loss > 0:
                pct_change = ((last_loss - first_loss) / first_loss) * 100
                if pct_change < -5:
                    trend_label = f"[green]{pct_change:+.1f}% (good)[/green]"
                elif pct_change > 5:
                    trend_label = f"[red]{pct_change:+.1f}% (rising)[/red]"
                else:
                    trend_label = f"[yellow]{pct_change:+.1f}% (flat)[/yellow]"
                arrow = "\u2193" if pct_change < 0 else "\u2191" if pct_change > 0 else "\u2192"
                table.add_row("Loss Trend", f"{spark} {arrow} {trend_label}")
            else:
                table.add_row("Loss Trend", spark)

        # Entropy Trend
        if len(self._entropy_history) >= 2:
            spark = _sparkline(self._entropy_history)
            first_val = self._entropy_history[0]
            last_val = self._entropy_history[-1]
            if first_val > 0:
                pct = ((last_val - first_val) / first_val) * 100
                arrow = "\u2193" if pct < 0 else "\u2191" if pct > 0 else "\u2192"
                if abs(pct) <= 15:
                    label = f"[green]{pct:+.1f}% (expected)[/green]"
                elif pct < -30:
                    label = f"[red]{pct:+.1f}% (possible collapse)[/red]"
                else:
                    label = f"[yellow]{pct:+.1f}%[/yellow]"
                table.add_row("Entropy Trend", f"{spark} {arrow} {label}")
            else:
                table.add_row("Entropy Trend", spark)

        # Grad Norm Trend
        if len(self._grad_norm_history) >= 2:
            spark = _sparkline(self._grad_norm_history)
            first_val = self._grad_norm_history[0]
            last_val = self._grad_norm_history[-1]
            if first_val > 0:
                pct = ((last_val - first_val) / first_val) * 100
                arrow = "\u2193" if pct < 0 else "\u2191" if pct > 0 else "\u2192"
                if pct <= 0:
                    label = f"[green]{pct:+.1f}% (good)[/green]"
                elif pct > 50:
                    label = f"[red]{pct:+.1f}% (unstable)[/red]"
                else:
                    label = f"[yellow]{pct:+.1f}%[/yellow]"
                table.add_row("Grad Norm Trend", f"{spark} {arrow} {label}")
            else:
                table.add_row("Grad Norm Trend", spark)

        # LR Trend — detect schedule shape
        if len(self._lr_history) >= 2:
            spark = _sparkline(self._lr_history)
            schedule_label = _detect_lr_schedule(self._lr_history)
            table.add_row("LR Trend", f"{spark} ({schedule_label})")

        # Learning Rate
        if "learning_rate" in self._metrics:
            table.add_row("Learning Rate", f"{self._metrics['learning_rate']:.2e}")

        # Best Eval Accuracy
        if self._eval_accuracy_history:
            best_acc = max(self._eval_accuracy_history)
            table.add_row("Best Eval Accuracy", f"[green]{best_acc:.1%}[/green]")

        # Best Eval Loss
        if self._eval_loss_history:
            best_eval_loss = min(self._eval_loss_history)
            table.add_row("Best Eval Loss", f"{best_eval_loss:.4f}")

        panel = Panel(
            table,
            title="[bold green]Training Complete[/bold green]",
            border_style="green",
        )
        console.print()
        console.print(panel)
