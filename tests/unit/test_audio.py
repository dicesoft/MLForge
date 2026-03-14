"""Unit tests for Phase 3a audio functionality."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from forgeml.config.models import AudioConfig
from forgeml.exceptions import AudioError, ConfigError

# ---------------------------------------------------------------------------
# AudioConfig validation tests
# ---------------------------------------------------------------------------


class TestAudioConfigValidation:
    """Tests for AudioConfig Pydantic model."""

    def test_default_values(self) -> None:
        cfg = AudioConfig()
        assert cfg.sample_rate == 16000
        assert cfg.max_duration == 30.0
        assert cfg.min_duration == 0.5
        assert cfg.language is None

    def test_custom_values(self) -> None:
        cfg = AudioConfig(
            sample_rate=22050,
            max_duration=60.0,
            min_duration=1.0,
            language="ar",
        )
        assert cfg.sample_rate == 22050
        assert cfg.max_duration == 60.0
        assert cfg.min_duration == 1.0
        assert cfg.language == "ar"

    def test_invalid_sample_rate(self) -> None:
        with pytest.raises(ValueError, match="Sample rate must be positive"):
            AudioConfig(sample_rate=0)

    def test_invalid_max_duration(self) -> None:
        with pytest.raises(ValueError, match="Max duration must be positive"):
            AudioConfig(max_duration=-1.0)

    def test_invalid_min_duration(self) -> None:
        with pytest.raises(ValueError, match="Min duration must be non-negative"):
            AudioConfig(min_duration=-0.5)

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(Exception):
            AudioConfig(unknown_field=True)


# ---------------------------------------------------------------------------
# Helper: create a mock librosa module
# ---------------------------------------------------------------------------


def _make_mock_librosa(
    load_return: tuple | None = None, load_side_effect: Exception | None = None
) -> MagicMock:
    """Create a mock librosa module with configurable load behaviour."""
    mock_librosa = MagicMock()
    if load_side_effect is not None:
        mock_librosa.load.side_effect = load_side_effect
    elif load_return is not None:
        mock_librosa.load.return_value = load_return
    else:
        mock_librosa.load.return_value = (np.zeros(16000), 16000)
    return mock_librosa


# ---------------------------------------------------------------------------
# AudioLoader tests
# ---------------------------------------------------------------------------


class TestAudioLoaderResampling:
    """Tests for AudioLoader resampling functionality."""

    def test_load_local_calls_librosa(self) -> None:
        """Verify that librosa.load is called with the correct sample rate."""
        mock_librosa = _make_mock_librosa(load_return=(np.zeros(22050), 22050))

        with patch.dict(sys.modules, {"librosa": mock_librosa}):
            # Re-import to pick up the mocked librosa
            from forgeml.data.audio_loader import AudioLoader

            loader = AudioLoader()

            with tempfile.TemporaryDirectory() as tmp_dir:
                audio_file = Path(tmp_dir) / "test.wav"
                audio_file.touch()

                loader.load_audio_data(
                    path=tmp_dir,
                    sample_rate=22050,
                    max_duration=30.0,
                    min_duration=0.0,
                )

                mock_librosa.load.assert_called()
                call_kwargs = mock_librosa.load.call_args
                assert call_kwargs[1]["sr"] == 22050


class TestAudioLoaderDurationFilter:
    """Tests for AudioLoader duration filtering."""

    def test_filter_short_audio(self) -> None:
        """Audio shorter than min_duration should be filtered out."""
        # 0.1 seconds at 16kHz = 1600 samples (too short for min=0.5s)
        mock_librosa = _make_mock_librosa(load_return=(np.zeros(1600), 16000))

        with patch.dict(sys.modules, {"librosa": mock_librosa}):
            from forgeml.data.audio_loader import AudioLoader

            loader = AudioLoader()

            with tempfile.TemporaryDirectory() as tmp_dir:
                audio_file = Path(tmp_dir) / "short.wav"
                audio_file.touch()

                with pytest.raises(AudioError, match="No valid audio files"):
                    loader.load_audio_data(
                        path=tmp_dir,
                        sample_rate=16000,
                        max_duration=30.0,
                        min_duration=0.5,
                    )

    def test_filter_long_audio(self) -> None:
        """Audio longer than max_duration should be filtered out."""
        # 60 seconds at 16kHz = 960000 samples (too long for max=30s)
        mock_librosa = _make_mock_librosa(load_return=(np.zeros(960000), 16000))

        with patch.dict(sys.modules, {"librosa": mock_librosa}):
            from forgeml.data.audio_loader import AudioLoader

            loader = AudioLoader()

            with tempfile.TemporaryDirectory() as tmp_dir:
                audio_file = Path(tmp_dir) / "long.wav"
                audio_file.touch()

                with pytest.raises(AudioError, match="No valid audio files"):
                    loader.load_audio_data(
                        path=tmp_dir,
                        sample_rate=16000,
                        max_duration=30.0,
                        min_duration=0.5,
                    )


class TestAudioLoaderCorruptFile:
    """Tests for AudioLoader corrupt file handling."""

    def test_corrupt_file_logged(self) -> None:
        """Corrupt files should be skipped, not crash the loader."""
        mock_librosa = _make_mock_librosa(load_side_effect=Exception("Corrupt audio file"))

        with patch.dict(sys.modules, {"librosa": mock_librosa}):
            from forgeml.data.audio_loader import AudioLoader

            loader = AudioLoader()

            with tempfile.TemporaryDirectory() as tmp_dir:
                audio_file = Path(tmp_dir) / "corrupt.wav"
                audio_file.touch()

                with pytest.raises(AudioError, match="No valid audio files"):
                    loader.load_audio_data(
                        path=tmp_dir,
                        sample_rate=16000,
                        max_duration=30.0,
                        min_duration=0.0,
                    )


class TestAudioLoaderMissingPath:
    """Tests for AudioLoader error handling."""

    def test_no_path_or_name_raises(self) -> None:
        from forgeml.data.audio_loader import AudioLoader

        loader = AudioLoader()
        with pytest.raises(ConfigError, match="must specify either"):
            loader.load_audio_data()


# ---------------------------------------------------------------------------
# Backend registration tests
# ---------------------------------------------------------------------------


class TestWhisperBackendRegistration:
    """Tests for Whisper backend self-registration."""

    def test_whisper_registered(self) -> None:
        # Importing the module triggers registration
        import forgeml.backends.whisper  # noqa: F401

        # get_backend checks requirements; use registry directly
        from forgeml.backends.registry import _REGISTRY

        assert "whisper" in _REGISTRY

    def test_whisper_supported_tasks(self) -> None:
        from forgeml.backends.whisper import WhisperBackend

        backend = WhisperBackend()
        assert "audio/asr" in backend.supported_tasks

    def test_whisper_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.whisper import WhisperBackend

        backend = WhisperBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)


class TestAudioClassificationBackendRegistration:
    """Tests for AudioClassification backend self-registration."""

    def test_audio_classification_registered(self) -> None:
        import forgeml.backends.audio_classification  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "audio-classification" in _REGISTRY

    def test_audio_classification_supported_tasks(self) -> None:
        from forgeml.backends.audio_classification import AudioClassificationBackend

        backend = AudioClassificationBackend()
        assert "audio/classification" in backend.supported_tasks

    def test_audio_classification_is_audio_backend(self) -> None:
        from forgeml.backends.audio_classification import AudioClassificationBackend
        from forgeml.backends.base import AudioBackend

        backend = AudioClassificationBackend()
        assert isinstance(backend, AudioBackend)


# ---------------------------------------------------------------------------
# CLI validation test
# ---------------------------------------------------------------------------


class TestTrainAudioRejectsTextTask:
    """Tests that train_audio rejects non-audio tasks."""

    def test_rejects_text_task(self) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.app import create_app

        app = create_app()
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "forge.yaml"
            config_path.write_text(
                "task:\n  type: text/chat\n"
                "model:\n  name: test\n"
                "dataset:\n  path: ./data\n"
                "training:\n  epochs: 1\n  batch_size: 1\n"
                "  learning_rate: 1e-4\n  max_seq_length: 512\n"
                "output:\n  dir: ./output\n",
                encoding="utf-8",
            )
            result = runner.invoke(app, ["train", "audio", "--config", str(config_path)])
            assert result.exit_code != 0


# ---------------------------------------------------------------------------
# WER evaluation tests
# ---------------------------------------------------------------------------


class TestWEREvaluation:
    """Tests for WER/CER computation."""

    def test_wer_perfect(self) -> None:
        from forgeml.evaluation.audio_eval import compute_wer

        refs = ["hello world", "test sentence"]
        hyps = ["hello world", "test sentence"]
        assert compute_wer(refs, hyps) == 0.0

    def test_wer_all_wrong(self) -> None:
        from forgeml.evaluation.audio_eval import compute_wer

        refs = ["hello world"]
        hyps = ["foo bar baz"]
        wer = compute_wer(refs, hyps)
        assert wer > 0.0

    def test_cer_perfect(self) -> None:
        from forgeml.evaluation.audio_eval import compute_cer

        refs = ["hello"]
        hyps = ["hello"]
        assert compute_cer(refs, hyps) == 0.0

    def test_cer_one_char_off(self) -> None:
        from forgeml.evaluation.audio_eval import compute_cer

        refs = ["hello"]
        hyps = ["hallo"]
        cer = compute_cer(refs, hyps)
        assert 0.0 < cer < 1.0

    def test_wer_empty_references(self) -> None:
        from forgeml.evaluation.audio_eval import compute_wer

        assert compute_wer([], []) == 0.0

    def test_cer_empty_references(self) -> None:
        from forgeml.evaluation.audio_eval import compute_cer

        assert compute_cer([], []) == 0.0
