"""Tests for forge status command."""

from __future__ import annotations

import json
from unittest.mock import patch

from forgeml.cli.status import (
    _check_config_validity,
    _get_last_run,
    _scan_models,
    collect_status,
)


class TestCheckConfigValidity:
    """Tests for config validity checking."""

    def test_missing_forge_yaml(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = _check_config_validity()
        assert result["config_valid"] is None
        assert "not found" in result["config_errors"][0]

    def test_valid_config(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "forge.yaml").write_text("task:\n  type: text/chat\n")
        with patch("forgeml.config.loader.load_config"):
            result = _check_config_validity()
        assert result["config_valid"] is True
        assert result["config_errors"] == []

    def test_invalid_config(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "forge.yaml").write_text("bad: yaml: content")
        with patch(
            "forgeml.config.loader.load_config",
            side_effect=Exception("validation error"),
        ):
            result = _check_config_validity()
        assert result["config_valid"] is False
        assert "validation error" in result["config_errors"][0]


class TestGetLastRun:
    """Tests for last run result reading."""

    def test_no_result_file(self, tmp_path):
        assert _get_last_run(tmp_path) is None

    def test_valid_result_file(self, tmp_path):
        data = {"status": "success", "run_id": "abc123", "duration_seconds": 42.0}
        (tmp_path / "train_result.json").write_text(json.dumps(data))
        result = _get_last_run(tmp_path)
        assert result["status"] == "success"
        assert result["run_id"] == "abc123"

    def test_corrupt_result_file(self, tmp_path):
        (tmp_path / "train_result.json").write_text("not json")
        assert _get_last_run(tmp_path) is None


class TestScanModels:
    """Tests for model directory scanning."""

    def test_no_output_dir(self, tmp_path):
        assert _scan_models(tmp_path / "nonexistent") == []

    def test_empty_output_dir(self, tmp_path):
        assert _scan_models(tmp_path) == []

    def test_finds_model_dirs(self, tmp_path):
        model_dir = tmp_path / "my-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        models = _scan_models(tmp_path)
        assert len(models) == 1
        assert "my-model" in models[0]

    def test_ignores_dirs_without_config(self, tmp_path):
        (tmp_path / "not-a-model").mkdir()
        assert _scan_models(tmp_path) == []

    def test_ignores_files(self, tmp_path):
        (tmp_path / "some-file.txt").write_text("hello")
        assert _scan_models(tmp_path) == []


class TestCollectStatus:
    """Tests for full status collection."""

    def test_collects_all_fields(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("forgeml.cli.status._get_gpu_status", return_value=None):
            data = collect_status()
        assert "config_valid" in data
        assert "config_errors" in data
        assert "last_run" in data
        assert "models" in data
        assert "gpu" in data

    def test_json_output(self, tmp_path, monkeypatch):
        """Verify the collected data is JSON-serializable."""
        monkeypatch.chdir(tmp_path)
        with patch("forgeml.cli.status._get_gpu_status", return_value=None):
            data = collect_status()
        # Must not raise
        serialized = json.dumps(data, default=str)
        parsed = json.loads(serialized)
        assert isinstance(parsed, dict)
