"""Unit tests for multimodal loader HF messages format support."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from forgeml.data.multimodal_loader import MultimodalLoader, _convert_hf_messages
from forgeml.exceptions import ConfigError

# ---------------------------------------------------------------------------
# _convert_hf_messages — role/content to from/value conversion
# ---------------------------------------------------------------------------


class TestConvertHfMessages:
    def test_basic_conversion(self) -> None:
        """Standard user/assistant messages convert to human/gpt."""
        messages = [
            {"role": "user", "content": "What is in this image?"},
            {"role": "assistant", "content": "A cat sitting on a mat."},
        ]
        result = _convert_hf_messages(messages)
        assert len(result) == 2
        assert result[0] == {"from": "human", "value": "What is in this image?"}
        assert result[1] == {"from": "gpt", "value": "A cat sitting on a mat."}

    def test_system_role(self) -> None:
        """System role maps to 'system'."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        result = _convert_hf_messages(messages)
        assert result[0]["from"] == "system"
        assert result[1]["from"] == "human"

    def test_nested_content_list(self) -> None:
        """Content as list of items (multimodal) extracts text parts."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "index": 0},
                    {"type": "text", "text": "What is in this image?"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "This is a cat."},
                ],
            },
        ]
        result = _convert_hf_messages(messages)
        assert len(result) == 2
        assert result[0]["value"] == "What is in this image?"
        assert result[1]["value"] == "This is a cat."

    def test_multiple_text_parts_joined(self) -> None:
        """Multiple text items in content should be joined with space."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at"},
                    {"type": "text", "text": "this image"},
                ],
            }
        ]
        result = _convert_hf_messages(messages)
        assert result[0]["value"] == "Look at this image"

    def test_empty_content_skipped(self) -> None:
        """Messages with empty content should be skipped."""
        messages = [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "A valid response"},
        ]
        result = _convert_hf_messages(messages)
        assert len(result) == 1
        assert result[0]["from"] == "gpt"

    def test_empty_list_content_skipped(self) -> None:
        """Messages with empty content list should be skipped."""
        messages = [
            {"role": "user", "content": []},
            {"role": "assistant", "content": "A response"},
        ]
        result = _convert_hf_messages(messages)
        assert len(result) == 1

    def test_content_list_with_only_image_skipped(self) -> None:
        """Content list with only image items (no text) should be skipped."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "index": 0}],
            }
        ]
        result = _convert_hf_messages(messages)
        assert len(result) == 0

    def test_unknown_role_preserved(self) -> None:
        """Unknown roles should be preserved as-is."""
        messages = [{"role": "tool", "content": "Some output"}]
        result = _convert_hf_messages(messages)
        assert result[0]["from"] == "tool"

    def test_empty_messages_list(self) -> None:
        """Empty input should return empty output."""
        assert _convert_hf_messages([]) == []

    def test_missing_role_key(self) -> None:
        """Message without role key should still work."""
        messages = [{"content": "No role here"}]
        result = _convert_hf_messages(messages)
        assert len(result) == 1
        assert result[0]["from"] == ""

    def test_content_with_non_dict_items(self) -> None:
        """Content list items that aren't dicts should be ignored."""
        messages = [
            {
                "role": "user",
                "content": [
                    "not a dict",
                    {"type": "text", "text": "valid text"},
                ],
            }
        ]
        result = _convert_hf_messages(messages)
        assert result[0]["value"] == "valid text"

    def test_string_content_preserved(self) -> None:
        """String content should be used directly."""
        messages = [{"role": "user", "content": "Simple string content"}]
        result = _convert_hf_messages(messages)
        assert result[0]["value"] == "Simple string content"


# ---------------------------------------------------------------------------
# Dict-wrapper JSON normalization
# ---------------------------------------------------------------------------

_SAMPLE = {
    "image": "img.jpg",
    "conversations": [
        {"from": "human", "value": "Describe this image."},
        {"from": "gpt", "value": "A photo."},
    ],
}


class TestDictWrapperJsonNormalization:
    """Regression tests for dict-wrapper JSON formats in _load_local."""

    def _write_and_load(self, tmp_dir: str, payload: Any) -> dict:
        json_path = Path(tmp_dir) / "data.json"
        json_path.write_text(json.dumps(payload), encoding="utf-8")
        loader = MultimodalLoader()
        return loader.load_multimodal_data(path=str(json_path), validate_images=False)

    def test_dict_wrapper_data_key(self) -> None:
        """{'data': [...]} should be accepted."""
        with tempfile.TemporaryDirectory() as tmp:
            result = self._write_and_load(tmp, {"data": [_SAMPLE]})
            assert result["conversations"] and len(result["conversations"]) == 1

    def test_dict_wrapper_annotations_key(self) -> None:
        """{'annotations': [...]} should be accepted."""
        with tempfile.TemporaryDirectory() as tmp:
            result = self._write_and_load(tmp, {"annotations": [_SAMPLE]})
            assert result["conversations"] and len(result["conversations"]) == 1

    def test_dict_wrapper_samples_key(self) -> None:
        """{'samples': [...]} should be accepted."""
        with tempfile.TemporaryDirectory() as tmp:
            result = self._write_and_load(tmp, {"samples": [_SAMPLE]})
            assert result["conversations"] and len(result["conversations"]) == 1

    def test_single_sample_dict(self) -> None:
        """A bare single-sample dict should be wrapped in a list."""
        with tempfile.TemporaryDirectory() as tmp:
            result = self._write_and_load(tmp, _SAMPLE)
            assert result["conversations"] and len(result["conversations"]) == 1

    def test_unrecognized_dict_raises(self) -> None:
        """Dict without recognizable keys should raise ConfigError."""
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ConfigError, match="got dict with keys"):
                self._write_and_load(tmp, {"foo": "bar"})

    def test_multiple_array_keys_first_wins(self) -> None:
        """When multiple known keys exist, priority order picks first."""
        with tempfile.TemporaryDirectory() as tmp:
            payload = {"data": [_SAMPLE], "annotations": [_SAMPLE, _SAMPLE]}
            result = self._write_and_load(tmp, payload)
            # 'data' comes first in priority, so only 1 sample
            assert len(result["conversations"]) == 1

    def test_plain_array_still_works(self) -> None:
        """Plain JSON array should still work (no regression)."""
        with tempfile.TemporaryDirectory() as tmp:
            result = self._write_and_load(tmp, [_SAMPLE])
            assert result["conversations"] and len(result["conversations"]) == 1
