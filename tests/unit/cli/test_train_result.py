"""Tests for TrainResult.to_dict() and save_json()."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeml.backends.result import TrainResult


@pytest.fixture
def sample_result():
    """Create a sample TrainResult for testing."""
    return TrainResult(
        model_path="/output/model",
        metrics={"loss": 0.5, "accuracy": 0.95},
        run_id="abc123",
        artifacts=["/output/model/config.json"],
        duration_seconds=123.456,
        checkpoint_path="/output/checkpoints/last",
        baseline_metrics={"loss": 1.0, "accuracy": 0.5},
    )


class TestToDict:
    """Tests for TrainResult.to_dict()."""

    def test_basic_structure(self, sample_result):
        d = sample_result.to_dict()
        assert d["status"] == "success"
        assert d["run_id"] == "abc123"
        assert d["model_path"] == "/output/model"
        assert d["metrics"] == {"loss": 0.5, "accuracy": 0.95}
        assert d["duration_seconds"] == 123.46
        assert d["artifacts"] == ["/output/model/config.json"]
        assert d["checkpoint_path"] == "/output/checkpoints/last"

    def test_has_timestamp(self, sample_result):
        d = sample_result.to_dict()
        assert "timestamp" in d
        # Should be ISO format
        assert "T" in d["timestamp"]

    def test_baseline_metrics(self, sample_result):
        d = sample_result.to_dict()
        assert d["baseline_metrics"] == {"loss": 1.0, "accuracy": 0.5}

    def test_empty_baseline(self):
        result = TrainResult(model_path="/m")
        d = result.to_dict()
        assert d["baseline_metrics"] is None

    def test_duration_rounding(self):
        result = TrainResult(model_path="/m", duration_seconds=1.999)
        d = result.to_dict()
        assert d["duration_seconds"] == 2.0

    def test_serializable(self, sample_result):
        d = sample_result.to_dict()
        # Must not raise
        serialized = json.dumps(d, default=str)
        parsed = json.loads(serialized)
        assert parsed["status"] == "success"


class TestSaveJson:
    """Tests for TrainResult.save_json()."""

    def test_creates_file(self, tmp_path, sample_result):
        result_path = sample_result.save_json(str(tmp_path))
        assert Path(result_path).exists()
        assert Path(result_path).name == "train_result.json"

    def test_valid_json(self, tmp_path, sample_result):
        result_path = sample_result.save_json(str(tmp_path))
        data = json.loads(Path(result_path).read_text(encoding="utf-8"))
        assert data["status"] == "success"
        assert data["run_id"] == "abc123"

    def test_creates_parent_dirs(self, tmp_path, sample_result):
        nested = tmp_path / "a" / "b" / "c"
        result_path = sample_result.save_json(str(nested))
        assert Path(result_path).exists()

    def test_overwrites_existing(self, tmp_path, sample_result):
        sample_result.save_json(str(tmp_path))
        sample_result.metrics["new_metric"] = 0.99
        result_path = sample_result.save_json(str(tmp_path))
        data = json.loads(Path(result_path).read_text(encoding="utf-8"))
        assert "new_metric" in data["metrics"]

    def test_defaults_to_model_path(self, tmp_path):
        model_dir = tmp_path / "my_model"
        model_dir.mkdir()
        result = TrainResult(model_path=str(model_dir), run_id="test")
        result_path = result.save_json()
        assert Path(result_path).parent == model_dir

    def test_file_model_path_uses_parent(self, tmp_path):
        model_file = tmp_path / "model.bin"
        model_file.write_text("fake")
        result = TrainResult(model_path=str(model_file), run_id="test")
        result_path = result.save_json()
        assert Path(result_path).parent == tmp_path

    def test_atomic_write_no_partial(self, tmp_path, sample_result):
        """Verify no .tmp files are left after successful write."""
        sample_result.save_json(str(tmp_path))
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert len(tmp_files) == 0
