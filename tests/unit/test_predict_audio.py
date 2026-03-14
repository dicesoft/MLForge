"""Unit tests for forge predict audio command."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()


class TestPredictAudio:
    """Tests for the predict_audio CLI command."""

    def test_predict_audio_missing_model(self, tmp_path: Path) -> None:
        """Error when no model is specified."""
        from forgeml.cli.predict import predict_app

        audio = tmp_path / "test.wav"
        audio.write_bytes(b"\x00" * 100)

        result = runner.invoke(predict_app, ["audio", str(audio)])
        assert result.exit_code != 0

    def test_predict_audio_nonexistent_path(self, tmp_path: Path) -> None:
        """Error for a missing model path."""
        from forgeml.cli.predict import predict_app

        audio = tmp_path / "test.wav"
        audio.write_bytes(b"\x00" * 100)

        result = runner.invoke(
            predict_app,
            ["audio", str(audio), "--model", "/nonexistent/path/model"],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_predict_audio_no_audio_files(self, tmp_path: Path) -> None:
        """Error when no recognized audio files found at input path."""
        from forgeml.cli.predict import predict_app

        # Create a non-audio file
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("not audio")

        result = runner.invoke(
            predict_app,
            ["audio", str(txt_file), "--model", "/some/model"],
        )
        assert result.exit_code != 0
        assert "No audio files" in result.output

    def test_predict_audio_nonexistent_input(self) -> None:
        """Error when input path does not exist."""
        from forgeml.cli.predict import predict_app

        result = runner.invoke(
            predict_app,
            ["audio", "/nonexistent/audio.wav", "--model", "/some/model"],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output


class TestCollectAudioFiles:
    """Tests for _collect_audio_files helper."""

    def test_collect_files_single(self, tmp_path: Path) -> None:
        """Single audio file is collected."""
        from forgeml.cli._predict_utils import collect_audio_files as _collect_audio_files

        wav = tmp_path / "test.wav"
        wav.write_bytes(b"\x00")
        result = _collect_audio_files(wav)
        assert len(result) == 1
        assert result[0] == wav

    def test_collect_files_dir(self, tmp_path: Path) -> None:
        """Directory with audio files returns all of them."""
        from forgeml.cli._predict_utils import collect_audio_files as _collect_audio_files

        for ext in (".wav", ".mp3", ".flac"):
            (tmp_path / f"audio{ext}").write_bytes(b"\x00")
        # Non-audio file should be excluded
        (tmp_path / "notes.txt").write_text("not audio")

        result = _collect_audio_files(tmp_path)
        assert len(result) == 3
        extensions = {f.suffix for f in result}
        assert extensions == {".wav", ".mp3", ".flac"}

    def test_collect_files_empty(self, tmp_path: Path) -> None:
        """Empty directory returns empty list."""
        from forgeml.cli._predict_utils import collect_audio_files as _collect_audio_files

        result = _collect_audio_files(tmp_path)
        assert result == []

    def test_collect_files_nonexistent(self, tmp_path: Path) -> None:
        """Non-existent path returns empty list."""
        from forgeml.cli._predict_utils import collect_audio_files as _collect_audio_files

        result = _collect_audio_files(tmp_path / "nope")
        assert result == []

    def test_collect_files_non_audio(self, tmp_path: Path) -> None:
        """Non-audio file returns empty list."""
        from forgeml.cli._predict_utils import collect_audio_files as _collect_audio_files

        txt = tmp_path / "data.csv"
        txt.write_text("a,b\n1,2\n")
        result = _collect_audio_files(txt)
        assert result == []
