"""Tests for detect_extras_from_config() — vision and embedding mappings."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from forgeml.venv.manager import detect_extras_from_config


@pytest.fixture()
def _write_config(tmp_path: Path):
    """Factory fixture: write a forge.yaml with a given task type and return its path."""

    def _inner(task_type: str, monitoring: bool = False) -> Path:
        cfg: dict = {"task": {"type": task_type}, "backend": "auto"}
        if monitoring:
            cfg["monitoring"] = {"tensorboard": True}
        config_path = tmp_path / "forge.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        return config_path

    return _inner


class TestDetectExtrasVision:
    """Vision task types must map to the correct extras."""

    def test_detect_extras_vision_classification(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("vision/classification"))
        assert "vision" in extras

    def test_detect_extras_vision_object_detection(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("vision/object_detection"))
        assert "ultralytics" in extras

    def test_detect_extras_vision_generation(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("vision/generation"))
        assert "diffusion" in extras


class TestDetectExtrasEmbedding:
    """text/embedding must include the embeddings extra."""

    def test_detect_extras_text_embedding(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("text/embedding"))
        assert "embeddings" in extras


class TestDetectExtrasAudio:
    """Audio task types must map to the correct extras."""

    def test_detect_extras_audio_asr(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("audio/asr"))
        assert "audio" in extras

    def test_detect_extras_audio_classification(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("audio/classification"))
        assert "audio" in extras


class TestDetectExtrasMultimodal:
    """Multimodal task types must map to the correct extras."""

    def test_detect_extras_multimodal_vlm(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("multimodal/vlm"))
        assert "multimodal" in extras


class TestDetectExtrasTabular:
    """Tabular task types must map to the correct extras."""

    def test_detect_extras_tabular_classification(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("tabular/classification"))
        assert "tabular" in extras

    def test_detect_extras_tabular_regression(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("tabular/regression"))
        assert "tabular" in extras

    def test_detect_extras_tabular_timeseries(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("tabular/timeseries"))
        assert "timeseries" in extras

    def test_tabular_does_not_get_timeseries(self, _write_config) -> None:
        """tabular/classification should NOT include timeseries extra."""
        extras = detect_extras_from_config(_write_config("tabular/classification"))
        assert "timeseries" not in extras

    def test_timeseries_does_not_get_tabular(self, _write_config) -> None:
        """tabular/timeseries should NOT include tabular extra."""
        extras = detect_extras_from_config(_write_config("tabular/timeseries"))
        assert "tabular" not in extras


class TestDetectExtrasBackendHints:
    """Backend-specific tabular extras."""

    def test_xgboost_backend_hint(self, tmp_path: Path) -> None:
        cfg = {"task": {"type": "tabular/classification"}, "backend": "xgboost"}
        config_path = tmp_path / "forge.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        extras = detect_extras_from_config(config_path)
        assert "xgboost" in extras

    def test_lightgbm_backend_hint(self, tmp_path: Path) -> None:
        cfg = {"task": {"type": "tabular/classification"}, "backend": "lightgbm"}
        config_path = tmp_path / "forge.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        extras = detect_extras_from_config(config_path)
        assert "lightgbm" in extras

    def test_catboost_backend_hint(self, tmp_path: Path) -> None:
        cfg = {"task": {"type": "tabular/classification"}, "backend": "catboost"}
        config_path = tmp_path / "forge.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        extras = detect_extras_from_config(config_path)
        assert "catboost" in extras


class TestDetectExtrasTextUnchanged:
    """Existing text/* behaviour must be preserved."""

    def test_detect_extras_text_chat_unchanged(self, _write_config) -> None:
        extras = detect_extras_from_config(_write_config("text/chat"))
        assert "torch" in extras
        assert "trl" in extras
        # Vision extras must NOT appear for text tasks
        assert "vision" not in extras
        assert "ultralytics" not in extras
        assert "diffusion" not in extras
