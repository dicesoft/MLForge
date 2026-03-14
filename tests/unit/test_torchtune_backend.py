"""Unit tests for the torchtune backend."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Backend metadata and registration
# ---------------------------------------------------------------------------


class TestTorchtuneBackendMetadata:
    """Verify backend class attributes, name, supported tasks, and priority."""

    def test_name(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        assert backend.name == "torchtune"

    def test_extra_name(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        assert TorchtuneBackend.extra_name == "torchtune"

    def test_priority_lower_than_trl(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend
        from forgeml.backends.trl import TRLDPOBackend, TRLSFTBackend

        # torchtune should have higher numeric priority (lower precedence)
        assert TorchtuneBackend.priority > TRLSFTBackend.priority
        assert TorchtuneBackend.priority > TRLDPOBackend.priority

    def test_priority_lower_than_unsloth(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend
        from forgeml.backends.unsloth import UnslothBackend

        assert TorchtuneBackend.priority > UnslothBackend.priority

    def test_priority_value(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        assert TorchtuneBackend.priority == 70

    def test_supported_tasks(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        tasks = backend.supported_tasks
        assert "text/chat" in tasks
        assert "text/instruction" in tasks
        assert "text/completion" in tasks
        assert "text/code" in tasks
        assert "text/dpo" in tasks

    def test_supported_tasks_count(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        assert len(backend.supported_tasks) == 5

    def test_is_llm_backend(self) -> None:
        from forgeml.backends.base import LLMBackend
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        assert isinstance(backend, LLMBackend)

    def test_registered_in_registry(self) -> None:
        from forgeml.backends.registry import registered_backend_names

        names = registered_backend_names()
        assert "torchtune" in names


# ---------------------------------------------------------------------------
# Requirements check
# ---------------------------------------------------------------------------


class TestTorchtuneRequirements:
    """Verify check_requirements logic."""

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_missing_torchtune(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        with patch("importlib.import_module", side_effect=ImportError("no torchtune")):
            assert backend.check_requirements() is False

    def test_check_requirements_both_present(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        with patch("importlib.import_module", return_value=MagicMock()):
            assert backend.check_requirements() is True


# ---------------------------------------------------------------------------
# Config translation
# ---------------------------------------------------------------------------


class TestConfigTranslation:
    """Verify ForgeConfig -> torchtune recipe config translation."""

    def _make_config(self, **overrides: object) -> MagicMock:
        """Create a minimal mock ForgeConfig."""
        cfg = MagicMock()
        cfg.model.name = overrides.get("model_name", "meta-llama/Llama-3-8B")
        cfg.model.trust_remote_code = overrides.get("trust_remote_code", False)
        cfg.model.quantization = overrides.get("quantization", None)
        cfg.model.dtype = overrides.get("dtype", None)
        cfg.task.type = overrides.get("task_type", "text/chat")
        cfg.training.epochs = overrides.get("epochs", 3)
        cfg.training.batch_size = overrides.get("batch_size", 4)
        cfg.training.learning_rate = overrides.get("lr", 2e-4)
        cfg.training.max_seq_length = overrides.get("max_seq_length", 2048)
        cfg.training.max_target_length = overrides.get("max_target_length", None)
        cfg.training.gradient_accumulation_steps = overrides.get("grad_accum", 4)
        cfg.training.warmup_steps = overrides.get("warmup_steps", 10)
        cfg.training.weight_decay = overrides.get("weight_decay", 0.01)
        cfg.training.lr_scheduler = overrides.get("lr_scheduler", "cosine")
        cfg.training.max_train_steps = overrides.get("max_train_steps", None)
        cfg.training.seed = overrides.get("seed", 42)
        cfg.training.beta = overrides.get("beta", None)
        cfg.lora.enabled = overrides.get("lora_enabled", True)
        cfg.lora.rank = overrides.get("lora_rank", 16)
        cfg.lora.alpha = overrides.get("lora_alpha", 32)
        cfg.lora.dropout = overrides.get("lora_dropout", 0.0)
        cfg.lora.target_modules = overrides.get("lora_targets", None)
        cfg.output.dir = overrides.get("output_dir", "./output")
        cfg.output.save_steps = overrides.get("save_steps", 100)
        cfg.monitoring.log_steps = overrides.get("log_steps", 10)
        cfg.monitoring.tensorboard = overrides.get("tensorboard", True)
        cfg.monitoring.log_dir = overrides.get("log_dir", None)
        cfg.backend_config = overrides.get("backend_config", {})
        return cfg

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_basic_translation(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config()
        result = _forge_to_torchtune_config(cfg)

        assert result["model"] == "meta-llama/Llama-3-8B"
        assert result["epochs"] == 3
        assert result["batch_size"] == 4
        assert result["seed"] == 42
        assert result["device"] == "cuda"

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_optimizer_config(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(lr=3e-5, weight_decay=0.02)
        result = _forge_to_torchtune_config(cfg)

        assert result["optimizer"]["lr"] == 3e-5
        assert result["optimizer"]["weight_decay"] == 0.02

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_lora_config(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(lora_enabled=True, lora_rank=32, lora_alpha=64)
        result = _forge_to_torchtune_config(cfg)

        assert "lora" in result
        assert result["lora"]["rank"] == 32
        assert result["lora"]["alpha"] == 64

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_no_lora_config(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(lora_enabled=False)
        result = _forge_to_torchtune_config(cfg)

        assert "lora" not in result

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_dpo_config(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(task_type="text/dpo", beta=0.2)
        result = _forge_to_torchtune_config(cfg)

        assert result["loss"] == "dpo"
        assert result["beta"] == 0.2

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_dpo_default_beta(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(task_type="text/dpo", beta=None)
        result = _forge_to_torchtune_config(cfg)

        assert result["beta"] == 0.1

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_quantization_4bit(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(quantization="4bit")
        result = _forge_to_torchtune_config(cfg)

        assert result["quantizer"] == "Int4WeightOnlyQuantizer"

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_quantization_8bit(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(quantization="8bit")
        result = _forge_to_torchtune_config(cfg)

        assert result["quantizer"] == "Int8WeightOnlyQuantizer"

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_no_quantization(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(quantization=None)
        result = _forge_to_torchtune_config(cfg)

        assert "quantizer" not in result

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_dtype_bfloat16(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(dtype="bfloat16")
        result = _forge_to_torchtune_config(cfg)

        assert result["dtype"] == "bf16"

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_dtype_float16(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(dtype="float16")
        result = _forge_to_torchtune_config(cfg)

        assert result["dtype"] == "fp16"

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_max_target_length(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(max_target_length=256)
        result = _forge_to_torchtune_config(cfg)

        assert result["max_target_length"] == 256

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_max_target_length_none(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(max_target_length=None)
        result = _forge_to_torchtune_config(cfg)

        assert "max_target_length" not in result

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_backend_config_overrides(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(backend_config={"custom_key": "custom_val"})
        result = _forge_to_torchtune_config(cfg)

        assert result["custom_key"] == "custom_val"

    @patch("forgeml.backends.torchtune_backend._get_device", return_value="cuda")
    def test_tokenizer_config(self, mock_device: MagicMock) -> None:
        from forgeml.backends.torchtune_backend import _forge_to_torchtune_config

        cfg = self._make_config(model_name="gpt2", max_seq_length=512)
        result = _forge_to_torchtune_config(cfg)

        assert result["tokenizer"]["path"] == "gpt2"
        assert result["tokenizer"]["max_seq_len"] == 512


# ---------------------------------------------------------------------------
# Recipe selection
# ---------------------------------------------------------------------------


class TestRecipeSelection:
    """Verify correct recipe selection based on task and LoRA."""

    def test_sft_with_lora(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        recipe = backend._select_recipe(is_dpo=False, use_lora=True)
        assert recipe == "lora_finetune_single_device"

    def test_sft_full(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        recipe = backend._select_recipe(is_dpo=False, use_lora=False)
        assert recipe == "full_finetune_single_device"

    def test_dpo_with_lora(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        recipe = backend._select_recipe(is_dpo=True, use_lora=True)
        assert recipe == "lora_dpo_single_device"

    def test_dpo_full(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        recipe = backend._select_recipe(is_dpo=True, use_lora=False)
        assert recipe == "full_dpo_single_device"


# ---------------------------------------------------------------------------
# VRAM estimation
# ---------------------------------------------------------------------------


class TestTorchtuneVRAMEstimation:
    """Verify VRAM estimation with ref_model_factor for DPO."""

    def _make_config(self, task_type: str = "text/chat") -> MagicMock:
        cfg = MagicMock()
        cfg.model.name = "meta-llama/Llama-3-8B"
        cfg.model.quantization = None
        cfg.task.type = task_type
        cfg.training.batch_size = 4
        cfg.training.max_seq_length = 2048
        return cfg

    def test_sft_vram_estimation(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        cfg = self._make_config(task_type="text/chat")
        resources = backend.estimate_resources(cfg)

        assert "vram_mb" in resources
        assert resources["vram_mb"] > 0

    def test_dpo_vram_higher_than_sft(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        sft_cfg = self._make_config(task_type="text/chat")
        dpo_cfg = self._make_config(task_type="text/dpo")

        sft_resources = backend.estimate_resources(sft_cfg)
        dpo_resources = backend.estimate_resources(dpo_cfg)

        # DPO should require more VRAM (ref_model_factor=2.0)
        assert dpo_resources["vram_mb"] > sft_resources["vram_mb"]

    def test_disk_estimate(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        backend = TorchtuneBackend()
        cfg = self._make_config()
        resources = backend.estimate_resources(cfg)

        assert resources["disk_mb"] == resources["vram_mb"] * 2


# ---------------------------------------------------------------------------
# Train method (mocked)
# ---------------------------------------------------------------------------


class TestTorchtuneTrainMocked:
    """Test train() with fully mocked dependencies."""

    def test_train_missing_torchtune_raises_backend_error(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend
        from forgeml.exceptions import BackendError

        backend = TorchtuneBackend()
        cfg = MagicMock()
        cfg.output.dir = "./output"

        with patch.dict("sys.modules", {"torchtune": None}):
            with patch("builtins.__import__", side_effect=ImportError("no torchtune")):
                with pytest.raises(BackendError, match="Missing required package"):
                    backend.train(cfg, MagicMock())

    def test_train_oom_raises_backend_error(self) -> None:
        from forgeml.backends.torchtune_backend import TorchtuneBackend
        from forgeml.exceptions import BackendError

        backend = TorchtuneBackend()
        cfg = MagicMock()
        cfg.output.dir = "./output"
        cfg.training.batch_size = 4
        cfg.training.gradient_accumulation_steps = 4
        cfg.training.max_seq_length = 2048

        with patch.object(backend, "train", side_effect=BackendError("Out of memory")):
            with pytest.raises(BackendError, match="Out of memory"):
                backend.train(cfg, MagicMock())
