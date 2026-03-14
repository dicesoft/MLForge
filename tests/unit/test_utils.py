"""Unit tests for forgeml.utils package."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import ForgeError
from forgeml.utils.imports import lazy_import
from forgeml.utils.paths import ensure_dir, get_forgeml_home
from forgeml.utils.platform import detect_arch, detect_gpu, detect_os, get_platform_info
from forgeml.utils.subprocess import safe_run


# ---------------------------------------------------------------------------
# lazy_import
# ---------------------------------------------------------------------------


class TestLazyImport:
    """Tests for the lazy_import helper."""

    def test_import_available_module(self) -> None:
        mod = lazy_import("json")
        assert hasattr(mod, "dumps")

    def test_import_submodule(self) -> None:
        mod = lazy_import("os.path")
        assert hasattr(mod, "join")

    def test_import_missing_module_raises(self) -> None:
        with pytest.raises(ImportError, match="not installed"):
            lazy_import("nonexistent_package_xyz_123")

    def test_import_error_includes_package_name(self) -> None:
        with pytest.raises(ImportError, match="nonexistent_package_xyz_123"):
            lazy_import("nonexistent_package_xyz_123")


# ---------------------------------------------------------------------------
# safe_run
# ---------------------------------------------------------------------------


class TestSafeRun:
    """Tests for the safe subprocess runner."""

    def test_successful_command(self) -> None:
        result = safe_run(["python", "-c", "print('hello')"])
        assert result.stdout.strip() == "hello"
        assert result.returncode == 0

    def test_command_not_found(self) -> None:
        with pytest.raises(ForgeError, match="Command not found"):
            safe_run(["nonexistent_binary_xyz_123"])

    def test_command_failure(self) -> None:
        with pytest.raises(ForgeError, match="Command failed"):
            safe_run(["python", "-c", "import sys; sys.exit(1)"])

    def test_empty_command_raises(self) -> None:
        with pytest.raises(ForgeError, match="empty command"):
            safe_run([])

    def test_timeout(self) -> None:
        with pytest.raises(ForgeError, match="timed out"):
            safe_run(["python", "-c", "import time; time.sleep(10)"], timeout=1)

    def test_capture_stderr(self) -> None:
        with pytest.raises(ForgeError, match="error output"):
            safe_run(
                [
                    "python",
                    "-c",
                    "import sys; sys.stderr.write('error output'); sys.exit(1)",
                ]
            )

    def test_no_capture(self) -> None:
        result = safe_run(["python", "-c", "print('hello')"], capture=False)
        assert result.returncode == 0
        assert result.stdout is None


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


class TestPaths:
    """Tests for path utilities."""

    def test_get_forgeml_home_returns_path(self) -> None:
        home = get_forgeml_home()
        assert isinstance(home, Path)
        assert "forgeml" in str(home).lower()

    def test_ensure_dir_creates_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "c"
        result = ensure_dir(target)
        assert result.exists()
        assert result.is_dir()

    def test_ensure_dir_existing_directory(self, tmp_path: Path) -> None:
        result = ensure_dir(tmp_path)
        assert result.exists()
        assert result == tmp_path.resolve()

    def test_ensure_dir_returns_resolved_path(self, tmp_path: Path) -> None:
        target = tmp_path / "subdir" / ".." / "actual"
        result = ensure_dir(target)
        assert result.is_absolute()
        assert ".." not in str(result)


# ---------------------------------------------------------------------------
# platform detection
# ---------------------------------------------------------------------------


class TestPlatformDetection:
    """Tests for platform detection utilities."""

    def test_detect_os_returns_known_value(self) -> None:
        result = detect_os()
        assert result in ("windows", "linux", "darwin")

    def test_detect_arch_returns_string(self) -> None:
        result = detect_arch()
        assert isinstance(result, str)
        assert len(result) > 0

    @patch("forgeml.utils.platform.shutil.which", return_value=None)
    def test_detect_gpu_no_nvidia_smi(self, mock_which: MagicMock) -> None:
        available, name = detect_gpu()
        assert available is False
        assert name is None

    @patch("forgeml.utils.platform.subprocess.run")
    @patch("forgeml.utils.platform.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_detect_gpu_with_nvidia(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="NVIDIA RTX 4090\n", stderr=""
        )
        available, name = detect_gpu()
        assert available is True
        assert name == "NVIDIA RTX 4090"

    @patch("forgeml.utils.platform.subprocess.run", side_effect=OSError("fail"))
    @patch("forgeml.utils.platform.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_detect_gpu_nvidia_smi_error(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        available, name = detect_gpu()
        assert available is False
        assert name is None

    @patch("forgeml.utils.platform.detect_gpu", return_value=(False, None))
    @patch("forgeml.utils.platform.detect_arch", return_value="x86_64")
    @patch("forgeml.utils.platform.detect_os", return_value="linux")
    def test_get_platform_info(
        self,
        mock_os: MagicMock,
        mock_arch: MagicMock,
        mock_gpu: MagicMock,
    ) -> None:
        info = get_platform_info()
        assert info.os == "linux"
        assert info.arch == "x86_64"
        assert info.gpu_available is False
        assert info.gpu_name is None
