"""Hardware utilization monitor callback with sparkline display."""

from __future__ import annotations

import collections
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_SPARK_CHARS = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"


class HardwareMonitorCallback:
    """Training callback that samples GPU/CPU/RAM and renders a compact Rich panel.

    Implements the TrainingCallback protocol.
    """

    def __init__(self, sample_interval: float = 0.5, history_size: int = 60) -> None:
        self._sample_interval = sample_interval
        self._history_size = history_size
        self._last_sample_time: float = 0.0
        self._has_gpu: bool = False
        self._gpu_detected: bool = False
        self._nvml_initialized: bool = False
        self._nvidia_smi_path: str | None = None

        # History deques — one per metric
        self._gpu_util: collections.deque[float] = collections.deque(maxlen=history_size)
        self._vram_pct: collections.deque[float] = collections.deque(maxlen=history_size)
        self._cpu_pct: collections.deque[float] = collections.deque(maxlen=history_size)
        self._ram_pct: collections.deque[float] = collections.deque(maxlen=history_size)

        # Latest absolute values for display
        self._vram_used_gb: float = 0.0
        self._vram_total_gb: float = 0.0
        self._ram_used_gb: float = 0.0
        self._ram_total_gb: float = 0.0
        self._gpu_util_val: float = 0.0
        self._cpu_util_val: float = 0.0

        # Eagerly detect GPU at construction time
        self._detect_gpu()

    # -- TrainingCallback protocol methods ------------------------------------

    def on_train_begin(self, **kwargs: Any) -> None:
        """Detect GPU and take first sample."""
        self._detect_gpu()
        self.sample()

    def on_step(self, step: int, loss: float, **kwargs: Any) -> None:
        """Sample if enough time has elapsed."""
        self._maybe_sample()

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], **kwargs: Any) -> None:
        """Sample at epoch boundary."""
        self._maybe_sample()

    def on_log(self, metrics: dict[str, Any], **kwargs: Any) -> None:
        """Sample on log events."""
        self._maybe_sample()

    def on_save(self, path: str, **kwargs: Any) -> None:
        """No-op."""

    def close(self) -> None:
        """Shutdown pynvml if it was initialized."""
        if self._nvml_initialized:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False

    # -- Public API -----------------------------------------------------------

    def sample(self) -> None:
        """Collect one set of hardware metrics and append to history."""
        now = time.monotonic()
        self._last_sample_time = now

        # Lazy retry GPU detection if first attempt failed
        if not self._gpu_detected:
            self._detect_gpu()

        # CPU / RAM via psutil
        try:
            import psutil

            self._cpu_util_val = psutil.cpu_percent(interval=None)
            self._cpu_pct.append(self._cpu_util_val)

            mem = psutil.virtual_memory()
            self._ram_used_gb = mem.used / (1024**3)
            self._ram_total_gb = mem.total / (1024**3)
            ram_pct = mem.percent
            self._ram_pct.append(ram_pct)
        except Exception:
            pass

        if not self._has_gpu:
            return

        # GPU util via pynvml, with torch.cuda fallback
        gpu_util = self._read_gpu_util()
        if gpu_util is not None:
            self._gpu_util_val = gpu_util
            self._gpu_util.append(gpu_util)

        # VRAM via torch.cuda
        vram = self._read_vram_torch()
        if vram is not None:
            free, total = vram
            used = total - free
            self._vram_used_gb = used / (1024**3)
            self._vram_total_gb = total / (1024**3)
            pct = (used / total * 100) if total > 0 else 0.0
            self._vram_pct.append(pct)

    def get_panel(self) -> Any:
        """Build a compact Rich Table showing hardware metrics with sparklines.

        Returns None if no data has been collected yet.
        """
        if not self._cpu_pct:
            return None

        from rich.panel import Panel
        from rich.table import Table

        table = Table(
            show_header=False,
            box=None,
            padding=(0, 1),
            expand=False,
        )
        table.add_column("metric", style="bold", no_wrap=True)
        table.add_column("value", no_wrap=True)
        table.add_column("spark", no_wrap=True)
        table.add_column("metric2", style="bold", no_wrap=True)
        table.add_column("value2", no_wrap=True)
        table.add_column("spark2", no_wrap=True)

        if self._has_gpu and (self._gpu_util or self._vram_pct):
            gpu_spark = self._build_sparkline(self._gpu_util)
            vram_spark = self._build_sparkline(self._vram_pct)
            gpu_display = f"{self._gpu_util_val:3.0f}%" if self._gpu_util else "N/A"
            table.add_row(
                "GPU",
                gpu_display,
                f"[dim]{gpu_spark}[/dim]",
                "VRAM",
                f"{self._vram_used_gb:.1f}/{self._vram_total_gb:.1f}G",
                f"[dim]{vram_spark}[/dim]",
            )

        cpu_spark = self._build_sparkline(self._cpu_pct)
        ram_spark = self._build_sparkline(self._ram_pct)
        table.add_row(
            "CPU",
            f"{self._cpu_util_val:3.0f}%",
            f"[dim]{cpu_spark}[/dim]",
            "RAM",
            f"{self._ram_used_gb:.1f}/{self._ram_total_gb:.1f}G",
            f"[dim]{ram_spark}[/dim]",
        )

        return Panel(table, title="[bold]Hardware[/bold]", border_style="dim", expand=False)

    # -- Internal helpers -----------------------------------------------------

    def _maybe_sample(self) -> None:
        """Sample only if at least ``_sample_interval`` seconds have passed."""
        now = time.monotonic()
        if now - self._last_sample_time >= self._sample_interval:
            self.sample()

    def _detect_gpu(self) -> None:
        """Detect whether an NVIDIA GPU is available (idempotent).

        Sets ``_has_gpu`` if torch.cuda is available, and initialises pynvml
        for GPU utilisation readings.  If pynvml is missing or fails,
        ``_has_gpu`` remains True so that VRAM (via torch.cuda) is still shown.
        """
        if self._gpu_detected:
            return
        self._gpu_detected = True

        try:
            import torch

            if torch.cuda.is_available():
                self._has_gpu = True
        except Exception:
            pass

        if self._has_gpu:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml_initialized = True
            except Exception:
                logger.debug(
                    "pynvml not available; GPU utilisation will fall back to "
                    "torch.cuda.utilization() or nvidia-smi"
                )

            # Cache nvidia-smi path for subprocess fallback
            if self._nvidia_smi_path is None:
                import shutil

                self._nvidia_smi_path = shutil.which("nvidia-smi")

    def _read_gpu_util(self) -> float | None:
        """Read GPU utilization percentage via pynvml, with torch.cuda fallback."""
        # Primary: pynvml (most accurate)
        if self._nvml_initialized:
            try:
                import pynvml

                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                return float(rates.gpu)
            except Exception:
                pass

        # Fallback: torch.cuda.utilization() (available in recent PyTorch)
        try:
            import torch

            if hasattr(torch.cuda, "utilization"):
                return float(torch.cuda.utilization(0))
        except Exception:
            pass

        # Last resort: nvidia-smi subprocess
        if self._nvidia_smi_path:
            try:
                import subprocess

                result = subprocess.run(
                    [
                        self._nvidia_smi_path,
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                        "--id=0",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if result.returncode == 0 and result.stdout.strip():
                    return float(result.stdout.strip())
            except Exception:
                pass

        return None

    def _read_vram_torch(self) -> tuple[int, int] | None:
        """Read VRAM (free, total) in bytes via torch.cuda."""
        try:
            import torch

            if torch.cuda.is_available():
                return torch.cuda.mem_get_info(0)
        except Exception:
            pass
        return None

    @staticmethod
    def _build_sparkline(history: collections.deque[float], width: int = 14) -> str:
        """Render the last ``width`` values as Unicode block characters."""
        if not history:
            return ""

        vals = list(history)[-width:]
        lo, hi = min(vals), max(vals)
        span = hi - lo if hi != lo else 1.0
        idx_max = len(_SPARK_CHARS) - 1
        return "".join(_SPARK_CHARS[int((v - lo) / span * idx_max)] for v in vals)
