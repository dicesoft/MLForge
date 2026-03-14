"""Tests for forgeml.venv.manager — pyproject.toml generation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from forgeml.venv.manager import _write_project_pyproject


@pytest.fixture()
def tmp_project(tmp_path: Path) -> Path:
    """Return a temporary directory to act as the project root."""
    return tmp_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_pyproject(project_dir: Path) -> str:
    return (project_dir / "pyproject.toml").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

MANAGER = "forgeml.venv.manager"


class TestWriteProjectPyproject:
    """Tests for _write_project_pyproject()."""

    @patch(
        f"{MANAGER}._detect_cuda_index_url", return_value="https://download.pytorch.org/whl/cu130"
    )
    @patch(f"{MANAGER}._get_forgeml_source", return_value=None)
    def test_cuda_detected_adds_torch_dependency(self, _src, _cuda, tmp_project: Path):
        """When CUDA is detected, torch>=2.0 must appear as a direct dependency."""
        _write_project_pyproject(tmp_project, "test-proj", ["monitoring", "torch", "trl"])
        content = _read_pyproject(tmp_project)

        assert '"torch>=2.0"' in content
        assert '"forgeml[monitoring,torch,trl]"' in content
        # Source override must reference the pytorch-cuda index
        assert 'torch = { index = "pytorch-cuda" }' in content
        assert "explicit = true" in content

    @patch(f"{MANAGER}._detect_cuda_index_url", return_value=None)
    @patch(f"{MANAGER}._get_forgeml_source", return_value=None)
    def test_no_cuda_omits_torch_dependency(self, _src, _cuda, tmp_project: Path):
        """Without CUDA, torch>=2.0 must NOT appear and no index block is written."""
        _write_project_pyproject(tmp_project, "test-proj", ["monitoring", "torch", "trl"])
        content = _read_pyproject(tmp_project)

        assert "torch>=2.0" not in content
        assert "[[tool.uv.index]]" not in content
        assert "pytorch-cuda" not in content
        # forgeml dependency should still be present
        assert '"forgeml[monitoring,torch,trl]"' in content

    @patch(
        f"{MANAGER}._detect_cuda_index_url", return_value="https://download.pytorch.org/whl/cu130"
    )
    @patch(f"{MANAGER}._get_forgeml_source", return_value=Path("D:/DiceSoft/Projects/MLForge"))
    def test_editable_and_cuda(self, _src, _cuda, tmp_project: Path):
        """Editable + CUDA: single [tool.uv.sources] with both forgeml and torch entries."""
        _write_project_pyproject(tmp_project, "test-proj", ["monitoring", "torch", "trl"])
        content = _read_pyproject(tmp_project)

        # Direct torch dependency
        assert '"torch>=2.0"' in content

        # Only one [tool.uv.sources] header
        assert content.count("[tool.uv.sources]") == 1

        # Both forgeml (editable) and torch/torchvision/torchaudio entries
        assert "forgeml = { path =" in content
        assert "editable = true" in content
        assert 'torch = { index = "pytorch-cuda" }' in content
        assert 'torchvision = { index = "pytorch-cuda" }' in content
        assert 'torchaudio = { index = "pytorch-cuda" }' in content

        # Index block
        assert 'url = "https://download.pytorch.org/whl/cu130"' in content
        assert "explicit = true" in content

    @patch(f"{MANAGER}._detect_cuda_index_url", return_value=None)
    @patch(f"{MANAGER}._get_forgeml_source", return_value=Path("/some/path"))
    def test_editable_no_cuda(self, _src, _cuda, tmp_project: Path):
        """Editable without CUDA: forgeml source present, no torch overrides."""
        _write_project_pyproject(tmp_project, "test-proj", ["monitoring", "torch", "trl"])
        content = _read_pyproject(tmp_project)

        assert "forgeml = { path =" in content
        assert "editable = true" in content
        assert "torch>=2.0" not in content
        assert "pytorch-cuda" not in content


# ---------------------------------------------------------------------------
# Contract tests — forgeml's own pyproject.toml
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestPyprojectExtras:
    """Verify that forgeml's pyproject.toml extras contain required packages."""

    @pytest.fixture(autouse=True)
    def _load_pyproject(self) -> None:
        with open(_REPO_ROOT / "pyproject.toml", "rb") as f:
            self._data = tomllib.load(f)

    def test_trl_extra_includes_bitsandbytes(self):
        """The trl extra must ship bitsandbytes for 4-bit quantization."""
        trl_deps = self._data["project"]["optional-dependencies"]["trl"]
        assert any("bitsandbytes" in dep for dep in trl_deps), (
            "bitsandbytes missing from [project.optional-dependencies].trl — "
            "4-bit quantization will fail for TRL-backend projects"
        )
