"""Unit tests for forge init template configs and dataset prompt replacement."""

from __future__ import annotations

import re

import pytest

from forgeml.cli.init_cmd import _load_template_config


class TestExternalizedTemplatesValid:
    """All text templates loaded from disk should use dataset.name (HF Hub)."""

    @pytest.mark.parametrize(
        "template_key",
        ["text/chat", "text/instruction", "text/dpo"],
    )
    def test_template_loads_from_disk(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None, f"Template {template_key} could not be loaded from disk"

    @pytest.mark.parametrize(
        "template_key",
        ["text/chat", "text/instruction", "text/dpo"],
    )
    def test_template_has_dataset_name(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None
        assert "  name: " in config, (
            f"Template {template_key} should use 'name:' for HF dataset"
        )

    @pytest.mark.parametrize(
        "template_key",
        ["text/chat", "text/instruction", "text/dpo"],
    )
    def test_template_does_not_have_local_path(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None
        assert "  path: " not in config, (
            f"Template {template_key} should not use 'path:' (use 'name:' for HF Hub)"
        )


class TestDatasetPromptReplacement:
    """Test that dataset path/name replacement works correctly with regex logic."""

    @staticmethod
    def _get_dataset_section(config: str) -> str:
        """Extract just the dataset: section from a YAML config string."""
        lines = config.split("\n")
        in_dataset = False
        section: list[str] = []
        for line in lines:
            if line.startswith("dataset:"):
                in_dataset = True
                section.append(line)
                continue
            if in_dataset:
                if line and not line[0].isspace() and line[0] != "#":
                    break  # next top-level key
                section.append(line)
        return "\n".join(section)

    def _apply_replacement(self, template_key: str, user_input: str) -> str:
        """Simulate the replacement logic from init_command (regex-based)."""
        config_content = _load_template_config(template_key)
        assert config_content is not None

        is_local = (
            user_input.startswith("./")
            or user_input.startswith(".\\")
            or any(
                user_input.endswith(ext)
                for ext in (".jsonl", ".json", ".csv", ".parquet")
            )
        )

        def _replace_dataset_field(m: re.Match[str]) -> str:
            indent = m.group(1)
            if is_local:
                return f"{indent}path: {user_input}"
            return f"{indent}name: {user_input}"

        replaced = False
        if "dataset:" in config_content:
            ds_start = config_content.index("dataset:")
            before = config_content[:ds_start]
            after = config_content[ds_start:]
            new_after, n = re.subn(
                r"(  )(?:name|path):\s*\S+",
                _replace_dataset_field,
                after,
                count=1,
            )
            if n > 0:
                config_content = before + new_after
                replaced = True
        if not replaced:
            config_content = re.sub(
                r"(  )(?:name|path):\s*\S+",
                _replace_dataset_field,
                config_content,
                count=1,
            )
        return config_content

    def test_hf_name_keeps_name_key(self) -> None:
        result = self._apply_replacement("text/chat", "my-org/my-dataset")
        ds = self._get_dataset_section(result)
        assert "  name: my-org/my-dataset" in ds
        assert "  path:" not in ds

    def test_local_path_switches_to_path_key(self) -> None:
        result = self._apply_replacement("text/chat", "./data/train.jsonl")
        ds = self._get_dataset_section(result)
        assert "  path: ./data/train.jsonl" in ds
        assert "  name:" not in ds

    def test_local_path_with_backslash(self) -> None:
        result = self._apply_replacement("text/instruction", ".\\data\\train.jsonl")
        ds = self._get_dataset_section(result)
        assert "  path: .\\data\\train.jsonl" in ds
        assert "  name:" not in ds

    def test_file_extension_detected_as_local(self) -> None:
        for ext in (".jsonl", ".json", ".csv", ".parquet"):
            result = self._apply_replacement("text/chat", f"data/file{ext}")
            ds = self._get_dataset_section(result)
            assert "  path:" in ds, f"Extension {ext} should be detected as local"

    def test_hf_name_preserves_other_config(self) -> None:
        result = self._apply_replacement("text/dpo", "custom/dpo-dataset")
        assert 'format: "dpo"' in result
        ds = self._get_dataset_section(result)
        assert "  name: custom/dpo-dataset" in ds


class TestAllTemplatesLoadFromDisk:
    """Verify every template in _TEMPLATE_FILE_MAP loads successfully."""

    @pytest.mark.parametrize(
        "template_key",
        [
            "text/chat",
            "text/instruction",
            "text/completion",
            "text/code",
            "text/dpo",
            "text/rlhf",
            "text/kto",
            "text/orpo",
            "text/embedding",
            "vision/classification",
            "vision/object_detection",
            "vision/generation",
            "audio/asr",
            "audio/classification",
            "multimodal/vlm",
            "tabular/classification",
            "tabular/regression",
            "tabular/timeseries",
        ],
    )
    def test_template_loads(self, template_key: str) -> None:
        config = _load_template_config(template_key)
        assert config is not None, f"Template {template_key} not found in configs/templates/"
        assert len(config) > 50, f"Template {template_key} is suspiciously short"
