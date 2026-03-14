"""Unit tests for hardware monitor callback."""

from __future__ import annotations

import collections
import time
from unittest.mock import MagicMock, patch

import pytest

from forgeml.monitoring.hardware import _SPARK_CHARS, HardwareMonitorCallback

# ---------------------------------------------------------------------------
# Sparkline rendering
# ---------------------------------------------------------------------------


class TestSparkline:
    def test_empty_history(self) -> None:
        cb = HardwareMonitorCallback()
        assert cb._build_sparkline(collections.deque()) == ""

    def test_constant_values(self) -> None:
        """All same values should produce a valid sparkline."""
        history: collections.deque[float] = collections.deque([50.0] * 10)
        spark = HardwareMonitorCallback._build_sparkline(history)
        assert len(spark) == 10
        # All values equal → all map to same char (any valid block char)
        assert len(set(spark)) == 1

    def test_ascending_values(self) -> None:
        """Ascending values should produce ascending block chars."""
        vals = [float(i) for i in range(8)]
        history: collections.deque[float] = collections.deque(vals)
        spark = HardwareMonitorCallback._build_sparkline(history)
        assert len(spark) == 8
        # First char should be lowest block, last should be highest
        assert spark[0] == _SPARK_CHARS[0]
        assert spark[-1] == _SPARK_CHARS[-1]

    def test_width_limits_output(self) -> None:
        """Sparkline should respect the width parameter."""
        history: collections.deque[float] = collections.deque(range(60))
        spark = HardwareMonitorCallback._build_sparkline(history, width=10)
        assert len(spark) == 10

    def test_two_values_min_max(self) -> None:
        history: collections.deque[float] = collections.deque([0.0, 100.0])
        spark = HardwareMonitorCallback._build_sparkline(history)
        assert spark[0] == _SPARK_CHARS[0]
        assert spark[1] == _SPARK_CHARS[-1]


# ---------------------------------------------------------------------------
# Sampling and throttling
# ---------------------------------------------------------------------------


class TestSampling:
    def test_sample_populates_cpu_ram(self) -> None:
        """sample() should populate CPU and RAM history (psutil available)."""
        cb = HardwareMonitorCallback()
        cb._has_gpu = False

        with patch("forgeml.monitoring.hardware.psutil", create=True) as mock_psutil:
            mock_psutil.cpu_percent.return_value = 25.0
            mem = MagicMock()
            mem.used = 8 * 1024**3
            mem.total = 32 * 1024**3
            mem.percent = 25.0
            mock_psutil.virtual_memory.return_value = mem

            # Patch the import inside sample()
            with patch.dict("sys.modules", {"psutil": mock_psutil}):
                cb.sample()

        assert len(cb._cpu_pct) == 1
        assert len(cb._ram_pct) == 1
        assert cb._cpu_util_val == 25.0
        assert cb._ram_used_gb == pytest.approx(8.0, abs=0.1)
        assert cb._ram_total_gb == pytest.approx(32.0, abs=0.1)

    def test_throttling(self) -> None:
        """_maybe_sample() should not sample more than 1/sec."""
        cb = HardwareMonitorCallback(sample_interval=1.0)
        cb._has_gpu = False
        cb._last_sample_time = time.monotonic()

        sample_count = 0
        original_sample = cb.sample

        def counting_sample():
            nonlocal sample_count
            sample_count += 1
            original_sample()

        cb.sample = counting_sample  # type: ignore[assignment]

        # Call _maybe_sample immediately — should NOT sample (too soon)
        cb._maybe_sample()
        assert sample_count == 0

    def test_sample_interval_elapsed(self) -> None:
        """_maybe_sample() should sample when enough time has passed."""
        cb = HardwareMonitorCallback(sample_interval=0.01)
        cb._has_gpu = False
        cb._last_sample_time = time.monotonic() - 1.0  # 1 sec ago

        sample_count = 0
        original_sample = cb.sample

        def counting_sample():
            nonlocal sample_count
            sample_count += 1
            original_sample()

        cb.sample = counting_sample  # type: ignore[assignment]

        cb._maybe_sample()
        assert sample_count == 1


# ---------------------------------------------------------------------------
# get_panel()
# ---------------------------------------------------------------------------


class TestGetPanel:
    def test_returns_none_when_no_data(self) -> None:
        cb = HardwareMonitorCallback()
        assert cb.get_panel() is None

    def test_returns_panel_with_data(self) -> None:
        from rich.panel import Panel

        cb = HardwareMonitorCallback()
        cb._cpu_pct.append(25.0)
        cb._ram_pct.append(30.0)
        cb._cpu_util_val = 25.0
        cb._ram_used_gb = 8.0
        cb._ram_total_gb = 32.0

        panel = cb.get_panel()
        assert isinstance(panel, Panel)

    def test_includes_gpu_row_when_available(self) -> None:
        from rich.panel import Panel

        cb = HardwareMonitorCallback()
        cb._has_gpu = True
        cb._gpu_util.append(45.0)
        cb._vram_pct.append(50.0)
        cb._gpu_util_val = 45.0
        cb._vram_used_gb = 8.0
        cb._vram_total_gb = 16.0
        cb._cpu_pct.append(25.0)
        cb._ram_pct.append(30.0)
        cb._cpu_util_val = 25.0
        cb._ram_used_gb = 8.0
        cb._ram_total_gb = 32.0

        panel = cb.get_panel()
        assert isinstance(panel, Panel)
        # The inner renderable is a Table with GPU row + CPU row = 2 rows
        assert panel.renderable.row_count == 2

    def test_cpu_only_panel(self) -> None:
        from rich.panel import Panel

        cb = HardwareMonitorCallback()
        cb._has_gpu = False
        cb._cpu_pct.append(25.0)
        cb._ram_pct.append(30.0)
        cb._cpu_util_val = 25.0
        cb._ram_used_gb = 8.0
        cb._ram_total_gb = 32.0

        panel = cb.get_panel()
        assert isinstance(panel, Panel)
        # CPU only = 1 row
        assert panel.renderable.row_count == 1


# ---------------------------------------------------------------------------
# TrainingCallback protocol methods
# ---------------------------------------------------------------------------


class TestDefaults:
    def test_default_sample_interval(self) -> None:
        cb = HardwareMonitorCallback()
        assert cb._sample_interval == 0.5

    def test_gpu_detection_called_in_init(self) -> None:
        """GPU detection should run eagerly at construction time."""
        with patch(
            "forgeml.monitoring.hardware.HardwareMonitorCallback._detect_gpu"
        ) as mock_detect:
            cb = HardwareMonitorCallback()
            mock_detect.assert_called_once()
            # _gpu_detected is set inside _detect_gpu, but since we mocked it,
            # verify it was called
            assert cb is not None

    def test_lazy_retry_gpu_detection_on_sample(self) -> None:
        """If GPU detection hasn't succeeded, sample() retries it."""
        cb = HardwareMonitorCallback()
        cb._gpu_detected = False  # Simulate failed initial detection
        with patch.object(cb, "_detect_gpu") as mock_detect:
            cb.sample()
            mock_detect.assert_called_once()


class TestCallbackProtocol:
    def test_on_train_begin(self) -> None:
        cb = HardwareMonitorCallback()
        with patch.object(cb, "_detect_gpu"), patch.object(cb, "sample"):
            cb.on_train_begin()
            cb._detect_gpu.assert_called_once()
            cb.sample.assert_called_once()

    def test_on_step_calls_maybe_sample(self) -> None:
        cb = HardwareMonitorCallback()
        with patch.object(cb, "_maybe_sample") as mock:
            cb.on_step(step=1, loss=0.5)
            mock.assert_called_once()

    def test_on_log_calls_maybe_sample(self) -> None:
        cb = HardwareMonitorCallback()
        with patch.object(cb, "_maybe_sample") as mock:
            cb.on_log(metrics={"loss": 0.5})
            mock.assert_called_once()

    def test_on_save_is_noop(self) -> None:
        cb = HardwareMonitorCallback()
        # Should not raise
        cb.on_save(path="/tmp/model")

    def test_close_shuts_down_nvml(self) -> None:
        cb = HardwareMonitorCallback()
        cb._nvml_initialized = True

        mock_pynvml = MagicMock()
        with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
            cb.close()

        assert not cb._nvml_initialized


# ---------------------------------------------------------------------------
# History deque sizing
# ---------------------------------------------------------------------------


class TestHistorySize:
    def test_custom_history_size(self) -> None:
        cb = HardwareMonitorCallback(history_size=10)
        assert cb._gpu_util.maxlen == 10
        assert cb._cpu_pct.maxlen == 10

    def test_default_history_size(self) -> None:
        cb = HardwareMonitorCallback()
        assert cb._gpu_util.maxlen == 60


# ---------------------------------------------------------------------------
# GPU utilization nvidia-smi fallback
# ---------------------------------------------------------------------------


class TestGpuUtilFallback:
    def test_nvidia_smi_fallback(self) -> None:
        """When pynvml and torch.cuda.utilization are unavailable,
        nvidia-smi subprocess should be used as a fallback."""
        cb = HardwareMonitorCallback()
        cb._nvml_initialized = False
        cb._nvidia_smi_path = "/usr/bin/nvidia-smi"

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "45\n"

        # Block both pynvml and torch fallbacks, allow subprocess
        with (
            patch.dict("sys.modules", {"torch": None}),
            patch(
                "subprocess.run",
                return_value=mock_result,
            ) as mock_run,
        ):
            val = cb._read_gpu_util()

        assert val == 45.0
        mock_run.assert_called_once_with(
            [
                "/usr/bin/nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            capture_output=True,
            text=True,
            timeout=2,
        )

    def test_nvidia_smi_not_found(self) -> None:
        """When _nvidia_smi_path is None, _read_gpu_util returns None
        (no subprocess attempted)."""
        cb = HardwareMonitorCallback()
        cb._nvml_initialized = False
        cb._nvidia_smi_path = None

        with patch.dict("sys.modules", {"torch": None}):
            val = cb._read_gpu_util()

        assert val is None

    def test_pynvml_takes_priority(self) -> None:
        """When pynvml works, nvidia-smi subprocess should never be called."""
        cb = HardwareMonitorCallback()
        cb._nvml_initialized = True
        cb._nvidia_smi_path = "/usr/bin/nvidia-smi"

        mock_pynvml = MagicMock()
        mock_rates = MagicMock()
        mock_rates.gpu = 72
        mock_pynvml.nvmlDeviceGetHandleByIndex.return_value = MagicMock()
        mock_pynvml.nvmlDeviceGetUtilizationRates.return_value = mock_rates

        with (
            patch.dict("sys.modules", {"pynvml": mock_pynvml}),
            patch("subprocess.run") as mock_run,
        ):
            val = cb._read_gpu_util()

        assert val == 72.0
        mock_run.assert_not_called()
