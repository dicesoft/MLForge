"""Tests for LoRA adapter merge utilities and CLI commands."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from forgeml.cli import app
from forgeml.exceptions import BackendError
from forgeml.utils.lora_merge import merge_lora_adapter, read_adapter_base_model

runner = CliRunner()


@contextmanager
def _noop_rich_model_loading(label=""):
    """No-op replacement for rich_model_loading in tests."""
    yield


# ---------------------------------------------------------------------------
# read_adapter_base_model
# ---------------------------------------------------------------------------


class TestReadAdapterBaseModel:
    """Tests for read_adapter_base_model."""

    def test_read_adapter_base_model_valid(self, tmp_path: Path) -> None:
        config = {"base_model_name_or_path": "meta-llama/Llama-2-7b-hf"}
        (tmp_path / "adapter_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        result = read_adapter_base_model(tmp_path)
        assert result == "meta-llama/Llama-2-7b-hf"

    def test_read_adapter_base_model_missing_file(self, tmp_path: Path) -> None:
        result = read_adapter_base_model(tmp_path)
        assert result is None

    def test_read_adapter_base_model_invalid_json(self, tmp_path: Path) -> None:
        (tmp_path / "adapter_config.json").write_text(
            "not valid json{{{", encoding="utf-8"
        )
        result = read_adapter_base_model(tmp_path)
        assert result is None

    def test_read_adapter_base_model_missing_key(self, tmp_path: Path) -> None:
        config = {"peft_type": "LORA", "r": 16}
        (tmp_path / "adapter_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        result = read_adapter_base_model(tmp_path)
        assert result is None


# ---------------------------------------------------------------------------
# merge_lora_adapter
# ---------------------------------------------------------------------------


class TestMergeLoraAdapter:
    """Tests for merge_lora_adapter."""

    def test_merge_lora_adapter_success(self, tmp_path: Path) -> None:
        adapter_path = tmp_path / "adapter"
        adapter_path.mkdir()
        output_path = tmp_path / "merged"

        mock_model = MagicMock()
        mock_merged = MagicMock()
        mock_model.merge_and_unload.return_value = mock_merged

        mock_peft = MagicMock()
        mock_peft.AutoPeftModelForCausalLM.from_pretrained.return_value = mock_model

        mock_tokenizer = MagicMock()
        mock_transformers = MagicMock()
        mock_transformers.AutoTokenizer.from_pretrained.return_value = mock_tokenizer

        mock_torch = MagicMock()
        mock_torch.float16 = "float16"

        with patch.dict(
            "sys.modules",
            {"peft": mock_peft, "torch": mock_torch, "transformers": mock_transformers},
        ), patch("forgeml.utils.progress.rich_model_loading", new=_noop_rich_model_loading):
            result = merge_lora_adapter(adapter_path, output_path)

        assert result == output_path
        mock_peft.AutoPeftModelForCausalLM.from_pretrained.assert_called_once()
        mock_model.merge_and_unload.assert_called_once()
        mock_merged.save_pretrained.assert_called_once_with(output_path)
        mock_tokenizer.save_pretrained.assert_called_once_with(output_path)

    def test_merge_lora_adapter_import_error(self, tmp_path: Path) -> None:
        adapter_path = tmp_path / "adapter"
        adapter_path.mkdir()
        output_path = tmp_path / "merged"

        with patch.dict("sys.modules", {"peft": None}):
            with pytest.raises(BackendError, match="peft is required"):
                merge_lora_adapter(adapter_path, output_path)

    def test_merge_lora_adapter_oom_cpu_fallback(self, tmp_path: Path) -> None:
        """OOM on GPU triggers automatic CPU fallback that succeeds."""
        adapter_path = tmp_path / "adapter"
        adapter_path.mkdir()
        output_path = tmp_path / "merged"

        mock_model = MagicMock()
        mock_merged = MagicMock()
        mock_model.merge_and_unload.return_value = mock_merged

        mock_peft = MagicMock()
        call_count = {"n": 0}

        def from_pretrained_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("CUDA out of memory")
            return mock_model

        mock_peft.AutoPeftModelForCausalLM.from_pretrained.side_effect = (
            from_pretrained_side_effect
        )

        mock_tokenizer = MagicMock()
        mock_transformers = MagicMock()
        mock_transformers.AutoTokenizer.from_pretrained.return_value = mock_tokenizer

        mock_torch = MagicMock()
        mock_torch.float16 = "float16"

        with patch.dict(
            "sys.modules",
            {"peft": mock_peft, "torch": mock_torch, "transformers": mock_transformers},
        ), patch("forgeml.utils.progress.rich_model_loading", new=_noop_rich_model_loading):
            result = merge_lora_adapter(adapter_path, output_path)

        assert result == output_path
        assert mock_peft.AutoPeftModelForCausalLM.from_pretrained.call_count == 2
        # Second call should use device_map="cpu"
        second_call = mock_peft.AutoPeftModelForCausalLM.from_pretrained.call_args_list[1]
        assert second_call.kwargs.get("device_map") == "cpu"
        mock_model.merge_and_unload.assert_called_once()
        mock_merged.save_pretrained.assert_called_once_with(output_path)

    def test_merge_lora_adapter_oom_already_cpu(self, tmp_path: Path) -> None:
        """OOM when already on CPU raises BackendError (no fallback)."""
        adapter_path = tmp_path / "adapter"
        adapter_path.mkdir()
        output_path = tmp_path / "merged"

        mock_peft = MagicMock()
        mock_peft.AutoPeftModelForCausalLM.from_pretrained.side_effect = RuntimeError(
            "CUDA out of memory"
        )
        mock_torch = MagicMock()
        mock_torch.float16 = "float16"

        with patch.dict(
            "sys.modules", {"peft": mock_peft, "torch": mock_torch, "transformers": MagicMock()}
        ), patch("forgeml.utils.progress.rich_model_loading", new=_noop_rich_model_loading):
            with pytest.raises(BackendError, match="LoRA merge failed"):
                merge_lora_adapter(adapter_path, output_path, device_map="cpu")


# ---------------------------------------------------------------------------
# CLI: convert gguf --auto-merge
# ---------------------------------------------------------------------------


class TestConvertGgufAutoMerge:
    """CLI tests for the --auto-merge flag."""

    def test_convert_gguf_auto_merge_no_adapter(self, tmp_path: Path) -> None:
        """--auto-merge on a normal model dir (no adapter_config.json) proceeds normally."""
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        # Create a fake safetensors file so it's not detected as adapter-only
        (model_dir / "model.safetensors").write_text("fake", encoding="utf-8")

        result = runner.invoke(
            app,
            ["convert", "gguf", "--model", str(model_dir), "--auto-merge"],
        )
        # It will fail later (no llama.cpp installed) but should NOT crash
        # on the auto-merge logic itself — the adapter detection is skipped
        # because model weights exist.
        # Exit code 6 = llama.cpp not installed, which is expected.
        assert result.exit_code == 6
        assert "LoRA adapter" not in result.output


# ---------------------------------------------------------------------------
# CLI: convert merge-lora
# ---------------------------------------------------------------------------


class TestConvertMergeLora:
    """CLI tests for the merge-lora command."""

    def test_merge_lora_help(self) -> None:
        result = runner.invoke(app, ["convert", "merge-lora", "--help"])
        assert result.exit_code == 0
        assert "--adapter" in result.output
        assert "--output" in result.output
        assert "--dtype" in result.output

    def test_merge_lora_nonexistent(self) -> None:
        result = runner.invoke(
            app,
            ["convert", "merge-lora", "--adapter", "/nonexistent_path_xyz"],
        )
        assert result.exit_code == 6
        assert "does not exist" in result.output
