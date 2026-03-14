"""Rich console singleton and formatting helpers."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any

from rich.console import Console

# Global consoles — respects NO_COLOR env var
_no_color = os.environ.get("NO_COLOR", "") != ""
console = Console(no_color=_no_color)
_err_console = Console(no_color=_no_color, stderr=True)

# Track whether quiet mode has been applied
_quiet_mode_applied = False


def setup_warning_filters(
    quiet: bool = True,
    filter_hf_symlinks: bool = True,
    filter_transformers_deprecation: bool = True,
    filter_pytorch_warnings: bool = True,
) -> None:
    """Configure Python warnings filters for cleaner training output.

    This function sets up filters to suppress common harmless warnings from
    ML libraries that clutter training output.

    Args:
        quiet: If True, apply all configured warning filters.
        filter_hf_symlinks: Filter HuggingFace symlink warnings (cache issues on Windows).
        filter_transformers_deprecation: Filter Transformers deprecation warnings.
        filter_pytorch_warnings: Filter PyTorch UserWarnings and FutureWarnings.
    """
    global _quiet_mode_applied

    if not quiet or _quiet_mode_applied:
        return

    _quiet_mode_applied = True

    # Set environment variables to reduce verbosity BEFORE any imports
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["DATASETS_VERBOSITY"] = "error"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Suppress huggingface_hub logger (uses logging, not warnings)
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    # HuggingFace unauthenticated access warnings
    warnings.filterwarnings("ignore", message=".*unauthenticated.*")

    # HuggingFace symlink warnings (common on Windows)
    if filter_hf_symlinks:
        warnings.filterwarnings(
            "ignore",
            message=".*not a valid symlink.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*cache is a symlink.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*symbolic link privilege not held.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*symlink.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*huggingface_hub.*cache.*",
            category=UserWarning,
        )

    # Transformers deprecation warnings (like logging_dir -> report_to)
    if filter_transformers_deprecation:
        warnings.filterwarnings(
            "ignore",
            message=".*logging_dir.*deprecated.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*`logging_dir` is deprecated.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*logging_dir.*removed.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*report_to.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*deprecated.*",
            category=FutureWarning,
            module="transformers",
        )

    # PyTorch warnings
    if filter_pytorch_warnings:
        warnings.filterwarnings(
            "ignore",
            message=".*torch.*deprecated.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*torch.*not supported.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*TypedStorage is deprecated.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*expandable_segments.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*CUDAAllocatorConfig.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*PAD/BOS/EOS tokens.*",
            category=UserWarning,
        )


def reset_warning_filters() -> None:
    """Reset warning filters to default state.

    Useful for testing or when you want to restore full warning output.
    """
    global _quiet_mode_applied
    warnings.resetwarnings()
    _quiet_mode_applied = False


def _can_encode_unicode() -> bool:
    """Check if stdout can encode Unicode symbols."""
    import sys

    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "✓".encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


# Pick symbols once at import time
if _can_encode_unicode():
    _SYM_OK, _SYM_ERR, _SYM_WARN, _SYM_INFO = "✓", "✗", "⚠", "ℹ"
else:
    _SYM_OK, _SYM_ERR, _SYM_WARN, _SYM_INFO = "+", "x", "!", "i"


def set_no_color(value: bool) -> None:
    """Override the no-color setting (called from --no-color flag).

    Args:
        value: True to disable color output.
    """
    global console, _err_console
    console = Console(no_color=value)
    _err_console = Console(no_color=value, stderr=True)


def _is_json_mode() -> bool:
    """Check if JSON output mode is active."""
    from forgeml.cli import callbacks

    return callbacks.json_mode


def json_output(data: dict[str, Any], *, file: Any = None) -> None:
    """Write a JSON object to stdout (or *file*).

    Uses ``default=str`` so datetime, Path, and other common types
    serialize without crashing.

    Args:
        data: The dictionary to serialize.
        file: Optional writable file object (defaults to ``sys.stdout``).
    """
    import json as json_lib
    import sys

    target = file or sys.stdout
    target.write(json_lib.dumps(data, indent=2, default=str) + "\n")
    target.flush()


def success(message: str) -> None:
    """Print a success message with green checkmark.

    Suppressed when ``--json`` is active.

    Args:
        message: The success message to display.
    """
    if _is_json_mode():
        return
    console.print(f"[green]{_SYM_OK}[/green] {message}")


def error(message: str) -> None:
    """Print an error message with red X to stderr.

    Always printed, even in JSON mode, since errors go to stderr.

    Args:
        message: The error message to display.
    """
    from rich.markup import escape

    _err_console.print(f"[red]{_SYM_ERR}[/red] {escape(message)}")


def warning(message: str) -> None:
    """Print a warning message with yellow triangle.

    Suppressed when ``--json`` is active.

    Args:
        message: The warning message to display.
    """
    if _is_json_mode():
        return
    from rich.markup import escape

    console.print(f"[yellow]{_SYM_WARN}[/yellow] {escape(message)}")


def info(message: str) -> None:
    """Print an info message with cyan info symbol.

    Suppressed when ``--json`` is active.

    Args:
        message: The info message to display.
    """
    if _is_json_mode():
        return
    from rich.markup import escape

    console.print(f"[cyan]{_SYM_INFO}[/cyan] {escape(message)}")


class TrainingProgressDisplay:
    """Rich Live display for training progress.

    Shows a progress bar with step/epoch counter, loss, learning rate, and ETA.
    When ``json_mode`` is active or stdout is not a TTY, emits JSONL events
    to stderr instead (rate-limited to max 1 line per second).
    """

    def __init__(self, total_steps: int, total_epochs: int) -> None:
        import sys

        self._total_steps = total_steps
        self._total_epochs = total_epochs
        self._current_step = 0
        self._current_epoch = 0
        self._current_loss: float | None = None
        self._current_lr: float | None = None
        self._live: Any = None
        self._start_time: float | None = None

        # Detect JSONL mode: explicit --json flag or non-TTY stdout
        self._jsonl_mode = _is_json_mode() or not sys.stdout.isatty()
        self._last_jsonl_time: float = 0.0

    def start(self) -> None:
        """Start the live display."""
        import time

        self._start_time = time.time()

        if self._jsonl_mode:
            self._emit_jsonl(
                {
                    "event": "train_start",
                    "total_steps": self._total_steps,
                    "total_epochs": self._total_epochs,
                }
            )
            return

        from rich.live import Live

        self._live = Live(self._build_display(), console=console, refresh_per_second=2)
        self._live.start()

    def update(
        self,
        step: int | None = None,
        epoch: int | None = None,
        loss: float | None = None,
        learning_rate: float | None = None,
    ) -> None:
        """Update the display with new training metrics."""
        if step is not None:
            self._current_step = step
        if epoch is not None:
            self._current_epoch = epoch
        if loss is not None:
            self._current_loss = loss
        if learning_rate is not None:
            self._current_lr = learning_rate

        if self._jsonl_mode:
            # Rate-limit to max 1 JSONL line per second
            import time

            now = time.time()
            if now - self._last_jsonl_time >= 1.0:
                data: dict[str, Any] = {
                    "event": "train_step",
                    "step": self._current_step,
                }
                if self._current_loss is not None:
                    data["loss"] = round(self._current_loss, 4)
                if self._current_lr is not None:
                    data["lr"] = self._current_lr
                if self._current_epoch is not None:
                    data["epoch"] = self._current_epoch
                self._emit_jsonl(data)
                self._last_jsonl_time = now
            return

        if self._live:
            self._live.update(self._build_display())

    def stop(self) -> None:
        """Stop the live display."""
        if self._jsonl_mode:
            self._emit_jsonl(
                {
                    "event": "train_end",
                    "final_step": self._current_step,
                }
            )
            return
        if self._live:
            self._live.stop()
            self._live = None

    def _emit_jsonl(self, data: dict[str, Any]) -> None:
        """Write a single JSONL event to stderr."""
        import json as json_lib
        import sys

        sys.stderr.write(json_lib.dumps(data, default=str) + "\n")
        sys.stderr.flush()

    def _build_display(self) -> Any:
        """Build the Rich renderable for the current state."""
        import time

        from rich.table import Table

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Label", style="bold cyan")
        table.add_column("Value")

        table.add_row("Step", f"{self._current_step}/{self._total_steps}")
        table.add_row("Epoch", f"{self._current_epoch}/{self._total_epochs}")

        if self._current_loss is not None:
            table.add_row("Loss", f"{self._current_loss:.4f}")
        if self._current_lr is not None:
            table.add_row("LR", f"{self._current_lr:.2e}")

        # ETA calculation
        if self._start_time and self._current_step > 0 and self._total_steps > 0:
            elapsed = time.time() - self._start_time
            steps_remaining = self._total_steps - self._current_step
            eta_seconds = (elapsed / self._current_step) * steps_remaining
            minutes, seconds = divmod(int(eta_seconds), 60)
            table.add_row("ETA", f"{minutes}m {seconds}s")

        # Progress fraction
        if self._total_steps > 0:
            pct = self._current_step / self._total_steps * 100
            table.add_row("Progress", f"{pct:.1f}%")

        return table
