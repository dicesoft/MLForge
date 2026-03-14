"""Standalone Rich progress display for non-HF backends.

Ultralytics, Diffusers, and other non-HuggingFace backends do not use
the HF Trainer (and therefore cannot use RichProgressCallback). This
module provides a standalone progress display that any backend can use.
"""

from __future__ import annotations

import time
from typing import Any


class ForgeProgressDisplay:
    """Rich progress display for non-HF training backends.

    Shows epoch/step progress, loss, timing info, and optionally
    additional metrics. Designed for backends like Ultralytics and
    Diffusers that have their own training loops.

    Usage::

        progress = ForgeProgressDisplay(total_epochs=10, total_steps=1000)
        progress.start()
        for epoch in range(10):
            for step in range(100):
                loss = train_step()
                progress.update(step=step, epoch=epoch, loss=loss)
        progress.stop()
    """

    def __init__(
        self,
        total_epochs: int = 1,
        total_steps: int = 0,
        quiet: bool = False,
        run_id: str | None = None,
        hw_monitor: Any | None = None,
    ) -> None:
        """Initialize the progress display.

        Args:
            total_epochs: Total number of training epochs.
            total_steps: Total number of training steps (0 if unknown).
            quiet: If True, suppress the display entirely.
            run_id: Optional run identifier to show in the display.
            hw_monitor: Optional HardwareMonitorCallback for live utilization display.
        """
        self._total_epochs = total_epochs
        self._total_steps = total_steps
        self._quiet = quiet
        self._run_id = run_id
        self._hw_monitor = hw_monitor

        self._current_step = 0
        self._current_epoch = 0
        self._current_loss: float | None = None
        self._extra_metrics: dict[str, float] = {}
        self._start_time: float | None = None
        self._live: Any = None

    def start(self) -> None:
        """Start the live progress display."""
        if self._quiet:
            return

        from rich.live import Live

        from forgeml.cli.console import console

        self._start_time = time.time()
        self._live = Live(
            self._build_display(),
            console=console,
            refresh_per_second=2,
        )
        self._live.start()

    def update(
        self,
        step: int | None = None,
        epoch: int | None = None,
        loss: float | None = None,
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Update the progress display with new training metrics.

        Args:
            step: Current global step number.
            epoch: Current epoch number.
            loss: Current loss value.
            metrics: Additional metrics to display (e.g. {"mAP": 0.85}).
        """
        if step is not None:
            self._current_step = step
        if epoch is not None:
            self._current_epoch = epoch
        if loss is not None:
            self._current_loss = loss
        if metrics:
            self._extra_metrics.update(metrics)

        if self._live:
            self._live.update(self._build_display())

    def stop(self) -> None:
        """Stop the live progress display."""
        if self._live:
            self._live.stop()
            self._live = None

    def __enter__(self) -> ForgeProgressDisplay:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def _build_display(self) -> Any:
        """Build the Rich renderable for the current state."""
        from rich.table import Table

        layout = Table(show_header=False, box=None, padding=(0, 1))
        layout.add_column("Label", style="bold cyan")
        layout.add_column("Value")

        if self._run_id:
            layout.add_row("Run", f"[cyan]{self._run_id}[/cyan]")

        # Epoch progress
        layout.add_row(
            "Epoch",
            f"{self._current_epoch + 1}/{self._total_epochs}",
        )

        # Step progress
        if self._total_steps > 0:
            layout.add_row(
                "Step",
                f"{self._current_step}/{self._total_steps}",
            )
        elif self._current_step > 0:
            layout.add_row("Step", str(self._current_step))

        # Loss
        if self._current_loss is not None:
            layout.add_row("Loss", f"{self._current_loss:.4f}")

        # Extra metrics
        for key, value in self._extra_metrics.items():
            layout.add_row(key, f"{value:.4f}")

        # Timing
        if self._start_time and self._current_step > 0:
            elapsed = time.time() - self._start_time
            steps_per_sec = self._current_step / elapsed
            layout.add_row("Speed", f"{steps_per_sec:.1f} steps/s")

            if self._total_steps > 0:
                steps_remaining = self._total_steps - self._current_step
                if steps_per_sec > 0:
                    eta_seconds = steps_remaining / steps_per_sec
                    minutes, seconds = divmod(int(eta_seconds), 60)
                    hours, minutes = divmod(minutes, 60)
                    if hours > 0:
                        layout.add_row("ETA", f"{hours}h {minutes}m {seconds}s")
                    else:
                        layout.add_row("ETA", f"{minutes}m {seconds}s")

        # Progress fraction
        if self._total_steps > 0:
            pct = self._current_step / self._total_steps * 100
            layout.add_row("Progress", f"{pct:.1f}%")

        # Append hardware panel if available
        if self._hw_monitor is not None:
            self._hw_monitor._maybe_sample()
            hw_panel = self._hw_monitor.get_panel()
            if hw_panel is not None:
                from rich.console import Group

                return Group(layout, hw_panel)

        return layout
