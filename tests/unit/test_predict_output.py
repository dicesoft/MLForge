"""Unit tests for predict --output file saving helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from forgeml.cli._predict_utils import (
    _OUTPUT_EXTENSIONS,
    PredictionKind,
    _write_csv,
    _write_json,
    _write_jsonl,
    _write_text,
    save_to_file as _save_to_file,
)

# ---------------------------------------------------------------------------
# _write_json
# ---------------------------------------------------------------------------


class TestWriteJson:
    def test_writes_pretty_json(self, tmp_path: Path) -> None:
        items = [{"label": "cat", "score": 0.95}]
        out = tmp_path / "out.json"
        _write_json(items, out)

        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded == items

    def test_multiple_items(self, tmp_path: Path) -> None:
        items = [{"a": 1}, {"b": 2}, {"c": 3}]
        out = tmp_path / "out.json"
        _write_json(items, out)

        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert len(loaded) == 3


# ---------------------------------------------------------------------------
# _write_jsonl
# ---------------------------------------------------------------------------


class TestWriteJsonl:
    def test_one_json_per_line(self, tmp_path: Path) -> None:
        items = [{"a": 1}, {"b": 2}]
        out = tmp_path / "out.jsonl"
        _write_jsonl(items, out)

        lines = out.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0]) == {"a": 1}
        assert json.loads(lines[1]) == {"b": 2}


# ---------------------------------------------------------------------------
# _write_csv per PredictionKind
# ---------------------------------------------------------------------------


class TestWriteCsv:
    @staticmethod
    def _read_csv(path: Path) -> list[list[str]]:
        """Read CSV rows, filtering out empty rows (Windows \r\n compat)."""
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        return [r for r in csv.reader(lines) if r]

    def test_vision_classification(self, tmp_path: Path) -> None:
        items = [
            {
                "image": "/path/to/cat.jpg",
                "predictions": [
                    {"label": "cat", "confidence": 0.95},
                    {"label": "dog", "confidence": 0.05},
                ],
            }
        ]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.VISION_CLASSIFICATION, "image")

        rows = self._read_csv(out)
        assert rows[0] == ["source", "predicted_class", "confidence"]
        assert rows[1][0] == "cat.jpg"
        assert rows[1][1] == "cat"

    def test_audio_asr(self, tmp_path: Path) -> None:
        items = [{"file": "audio.wav", "transcription": "hello world"}]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.AUDIO_ASR, "file")

        rows = self._read_csv(out)
        assert rows[0] == ["source", "transcription"]
        assert rows[1][1] == "hello world"

    def test_ml_classification_with_probability(self, tmp_path: Path) -> None:
        items = [{"row": 0, "predicted": "A", "probability": 0.8}]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.ML_CLASSIFICATION, "row")

        rows = self._read_csv(out)
        assert "probability" in rows[0]

    def test_ml_timeseries(self, tmp_path: Path) -> None:
        items = [{"ds": "2025-01-01", "yhat": 1.5, "yhat_lower": 1.0, "yhat_upper": 2.0}]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.ML_TIMESERIES, "ds")

        rows = self._read_csv(out)
        assert rows[0] == ["ds", "yhat", "yhat_lower", "yhat_upper"]

    def test_multimodal(self, tmp_path: Path) -> None:
        items = [{"image": "img.jpg", "prompt": "Describe", "generated_text": "A cat"}]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.MULTIMODAL, "image")

        rows = self._read_csv(out)
        assert rows[0] == ["source", "prompt", "response"]

    def test_llm(self, tmp_path: Path) -> None:
        items = [{"prompt": "Hello", "generated_text": "Hi there!"}]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.LLM, "prompt")

        rows = self._read_csv(out)
        assert rows[0] == ["prompt", "response"]

    def test_audio_classification(self, tmp_path: Path) -> None:
        items = [
            {
                "file": "/p/speech.wav",
                "predictions": [{"label": "speech", "confidence": 0.99}],
            }
        ]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.AUDIO_CLASSIFICATION, "file")

        rows = self._read_csv(out)
        assert rows[0] == ["source", "predicted_class", "confidence"]
        assert rows[1][0] == "speech.wav"

    def test_vision_classification_error_row(self, tmp_path: Path) -> None:
        items = [{"image": "/p/bad.jpg", "error": "Failed to load"}]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.VISION_CLASSIFICATION, "image")

        rows = self._read_csv(out)
        assert rows[1][1] == "ERROR"

    def test_csv_no_empty_rows(self, tmp_path: Path) -> None:
        """Verify CSV output has no blank lines (Windows \\r\\n double-newline bug)."""
        items = [
            {"prompt": "Hello", "generated_text": "Hi"},
            {"prompt": "Bye", "generated_text": "See ya"},
        ]
        out = tmp_path / "out.csv"
        _write_csv(items, out, PredictionKind.LLM, "prompt")

        raw = out.read_bytes()
        # Should not contain \r\n\r\n (double blank line)
        assert b"\r\n\r\n" not in raw, "CSV has empty rows (double newline)"
        # Should not contain \n\n either
        assert b"\n\n" not in raw, "CSV has empty rows (double LF)"


# ---------------------------------------------------------------------------
# _write_text
# ---------------------------------------------------------------------------


class TestWriteText:
    def test_vision_classification_text(self, tmp_path: Path) -> None:
        items = [
            {
                "image": "/p/cat.jpg",
                "predictions": [{"label": "cat", "confidence": 0.95}],
            }
        ]
        out = tmp_path / "out.txt"
        _write_text(items, out, PredictionKind.VISION_CLASSIFICATION, "image")

        text = out.read_text(encoding="utf-8")
        assert "cat.jpg" in text
        assert "cat" in text

    def test_llm_text(self, tmp_path: Path) -> None:
        items = [{"prompt": "Hi", "generated_text": "Hello!"}]
        out = tmp_path / "out.txt"
        _write_text(items, out, PredictionKind.LLM, "prompt")

        text = out.read_text(encoding="utf-8")
        assert "Prompt: Hi" in text
        assert "Response: Hello!" in text

    def test_multimodal_text(self, tmp_path: Path) -> None:
        items = [{"image": "img.jpg", "prompt": "Describe", "generated_text": "A cat"}]
        out = tmp_path / "out.txt"
        _write_text(items, out, PredictionKind.MULTIMODAL, "image")

        text = out.read_text(encoding="utf-8")
        assert "Image: img.jpg" in text
        assert "Response: A cat" in text

    def test_ml_classification_text(self, tmp_path: Path) -> None:
        items = [{"row": 0, "predicted": "A", "probability": 0.9}]
        out = tmp_path / "out.txt"
        _write_text(items, out, PredictionKind.ML_CLASSIFICATION, "row")

        text = out.read_text(encoding="utf-8")
        assert "Row 0: A" in text
        assert "prob=0.9000" in text


# ---------------------------------------------------------------------------
# _save_to_file
# ---------------------------------------------------------------------------


class TestSaveToFile:
    def test_json_format(self, tmp_path: Path) -> None:
        data = [{"prompt": "hi", "generated_text": "hey"}]
        out = str(tmp_path / "out.json")
        _save_to_file(data, out, PredictionKind.LLM)

        loaded = json.loads(Path(out).read_text(encoding="utf-8"))
        assert loaded == data

    def test_jsonl_format(self, tmp_path: Path) -> None:
        data = [{"prompt": "a"}, {"prompt": "b"}]
        out = str(tmp_path / "out.jsonl")
        _save_to_file(data, out, PredictionKind.LLM)

        lines = Path(out).read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2

    def test_csv_format(self, tmp_path: Path) -> None:
        data = [{"prompt": "hi", "generated_text": "hey"}]
        out = str(tmp_path / "out.csv")
        _save_to_file(data, out, PredictionKind.LLM)

        text = Path(out).read_text(encoding="utf-8")
        assert "prompt" in text

    def test_txt_format(self, tmp_path: Path) -> None:
        data = [{"prompt": "hi", "generated_text": "hey"}]
        out = str(tmp_path / "out.txt")
        _save_to_file(data, out, PredictionKind.LLM)

        text = Path(out).read_text(encoding="utf-8")
        assert "Prompt: hi" in text

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        from click.exceptions import Exit

        out = str(tmp_path / "out.xyz")
        with pytest.raises(Exit):
            _save_to_file([{"a": 1}], out, PredictionKind.LLM)

    def test_single_dict_wrapped_in_list(self, tmp_path: Path) -> None:
        data = {"prompt": "hi", "generated_text": "hey"}
        out = str(tmp_path / "out.json")
        _save_to_file(data, out, PredictionKind.LLM)

        loaded = json.loads(Path(out).read_text(encoding="utf-8"))
        assert isinstance(loaded, list)
        assert len(loaded) == 1

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        out = str(tmp_path / "sub" / "dir" / "out.json")
        _save_to_file([{"a": 1}], out, PredictionKind.LLM)

        assert Path(out).exists()

    def test_output_extensions_map(self) -> None:
        assert ".json" in _OUTPUT_EXTENSIONS
        assert ".jsonl" in _OUTPUT_EXTENSIONS
        assert ".csv" in _OUTPUT_EXTENSIONS
        assert ".txt" in _OUTPUT_EXTENSIONS
