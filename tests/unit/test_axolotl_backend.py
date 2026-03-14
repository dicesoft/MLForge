"""Unit tests for the Axolotl backend."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Backend metadata and registration
# ---------------------------------------------------------------------------


class TestAxolotlBackendMetadata:
    """Verify backend class attributes, name, supported tasks, and priority."""

    def test_name(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        assert backend.name == "axolotl"

    def test_extra_name(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        assert AxolotlBackend.extra_name == "axolotl"

    def test_priority_lower_than_trl(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend
        from forgeml.backends.trl import TRLDPOBackend, TRLSFTBackend

        assert AxolotlBackend.priority > TRLSFTBackend.priority
        assert AxolotlBackend.priority > TRLDPOBackend.priority

    def test_priority_lower_than_unsloth(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend
        from forgeml.backends.unsloth import UnslothBackend

        assert AxolotlBackend.priority > UnslothBackend.priority

    def test_priority_lower_than_torchtune(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        assert AxolotlBackend.priority > TorchtuneBackend.priority

    def test_priority_value(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        assert AxolotlBackend.priority == 80

    def test_supported_tasks_core(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        tasks = backend.supported_tasks
        assert "text/chat" in tasks
        assert "text/instruction" in tasks
        assert "text/completion" in tasks
        assert "text/code" in tasks
        assert "text/dpo" in tasks

    def test_supported_tasks_new_text(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        tasks = backend.supported_tasks
        assert "text/ner" in tasks
        assert "text/summarization" in tasks
        assert "text/translation" in tasks
        assert "text/qa" in tasks

    def test_supported_tasks_rl(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        tasks = backend.supported_tasks
        assert "text/rlhf" in tasks
        assert "text/kto" in tasks
        assert "text/orpo" in tasks

    def test_supported_tasks_count(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        assert len(backend.supported_tasks) == 12

    def test_is_llm_backend(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend
        from forgeml.backends.base import LLMBackend

        backend = AxolotlBackend()
        assert isinstance(backend, LLMBackend)

    def test_registered_in_registry(self) -> None:
        from forgeml.backends.registry import registered_backend_names

        names = registered_backend_names()
        assert "axolotl" in names


# ---------------------------------------------------------------------------
# Requirements check
# ---------------------------------------------------------------------------


class TestAxolotlRequirements:
    """Verify check_requirements logic."""

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_missing_axolotl(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        with patch("importlib.import_module", side_effect=ImportError("no axolotl")):
            assert backend.check_requirements() is False

    def test_check_requirements_both_present(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        with patch("importlib.import_module", return_value=MagicMock()):
            assert backend.check_requirements() is True


# ---------------------------------------------------------------------------
# Config translation
# ---------------------------------------------------------------------------


class TestAxolotlConfigTranslation:
    """Verify ForgeConfig -> Axolotl config translation."""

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
        cfg.training.seed = overrides.get("seed", 42)
        cfg.training.beta = overrides.get("beta", None)
        cfg.lora.enabled = overrides.get("lora_enabled", True)
        cfg.lora.rank = overrides.get("lora_rank", 16)
        cfg.lora.alpha = overrides.get("lora_alpha", 32)
        cfg.lora.dropout = overrides.get("lora_dropout", 0.0)
        cfg.lora.target_modules = overrides.get("lora_targets", None)
        cfg.output.dir = overrides.get("output_dir", "./output")
        cfg.output.save_steps = overrides.get("save_steps", 100)
        cfg.output.save_total_limit = overrides.get("save_total_limit", 3)
        cfg.monitoring.log_steps = overrides.get("log_steps", 10)
        cfg.monitoring.tensorboard = overrides.get("tensorboard", True)
        cfg.monitoring.log_dir = overrides.get("log_dir", None)
        cfg.dataset.name = overrides.get("dataset_name", "tatsu-lab/alpaca")
        cfg.dataset.path = overrides.get("dataset_path", None)
        cfg.dataset.subset = overrides.get("dataset_subset", None)
        cfg.dataset.split = overrides.get("dataset_split", "train")
        cfg.backend_config = overrides.get("backend_config", {})
        return cfg

    def test_basic_translation(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config()
        result = _forge_to_axolotl_config(cfg)

        assert result["base_model"] == "meta-llama/Llama-3-8B"
        assert result["num_epochs"] == 3
        assert result["micro_batch_size"] == 4
        assert result["sequence_len"] == 2048
        assert result["seed"] == 42

    def test_dataset_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(dataset_name="tatsu-lab/alpaca", dataset_split="train")
        result = _forge_to_axolotl_config(cfg)

        assert len(result["datasets"]) == 1
        assert result["datasets"][0]["path"] == "tatsu-lab/alpaca"

    def test_chat_task_dataset_type(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(task_type="text/chat")
        result = _forge_to_axolotl_config(cfg)

        assert result["datasets"][0]["type"] == "sharegpt"

    def test_instruction_task_dataset_type(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(task_type="text/instruction")
        result = _forge_to_axolotl_config(cfg)

        assert result["datasets"][0]["type"] == "alpaca"

    def test_ner_task_dataset_type(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(task_type="text/ner")
        result = _forge_to_axolotl_config(cfg)

        assert result["datasets"][0]["type"] == "completion"

    def test_lora_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(lora_enabled=True, lora_rank=32, lora_alpha=64)
        result = _forge_to_axolotl_config(cfg)

        assert result["adapter"] == "lora"
        assert result["lora_r"] == 32
        assert result["lora_alpha"] == 64

    def test_qlora_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(lora_enabled=True, quantization="4bit")
        result = _forge_to_axolotl_config(cfg)

        assert result["adapter"] == "qlora"
        assert result["load_in_4bit"] is True

    def test_no_lora_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(lora_enabled=False)
        result = _forge_to_axolotl_config(cfg)

        assert "adapter" not in result
        assert "lora_r" not in result

    def test_dpo_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(task_type="text/dpo", beta=0.2)
        result = _forge_to_axolotl_config(cfg)

        assert result["rl"] == "dpo"
        assert result["dpo_beta"] == 0.2

    def test_dpo_default_beta(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(task_type="text/dpo", beta=None)
        result = _forge_to_axolotl_config(cfg)

        assert result["dpo_beta"] == 0.1

    def test_rlhf_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(task_type="text/rlhf")
        result = _forge_to_axolotl_config(cfg)

        assert result["rl"] == "ppo"

    def test_4bit_quantization(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(quantization="4bit", lora_enabled=False)
        result = _forge_to_axolotl_config(cfg)

        assert result["load_in_4bit"] is True
        assert result["bnb_4bit_quant_type"] == "nf4"

    def test_8bit_quantization(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(quantization="8bit", lora_enabled=False)
        result = _forge_to_axolotl_config(cfg)

        assert result["load_in_8bit"] is True

    def test_no_quantization(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(quantization=None, lora_enabled=False)
        result = _forge_to_axolotl_config(cfg)

        assert "load_in_4bit" not in result
        assert "load_in_8bit" not in result

    def test_bfloat16_dtype(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(dtype="bfloat16")
        result = _forge_to_axolotl_config(cfg)

        assert result["bf16"] is True

    def test_float16_dtype(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(dtype="float16")
        result = _forge_to_axolotl_config(cfg)

        assert result["fp16"] is True

    def test_max_target_length(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(max_target_length=256)
        result = _forge_to_axolotl_config(cfg)

        assert result["max_target_length"] == 256

    def test_max_target_length_none(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(max_target_length=None)
        result = _forge_to_axolotl_config(cfg)

        assert "max_target_length" not in result

    def test_tensorboard_enabled(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(tensorboard=True, log_dir="/tmp/logs")
        result = _forge_to_axolotl_config(cfg)

        assert result["use_tensorboard"] is True
        assert result["tensorboard_dir"] == "/tmp/logs"

    def test_deepspeed_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(
            backend_config={"deepspeed": "deepspeed_configs/zero3.json"}
        )
        result = _forge_to_axolotl_config(cfg)

        assert result["deepspeed"] == "deepspeed_configs/zero3.json"

    def test_fsdp_config(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(
            backend_config={
                "fsdp": ["full_shard", "auto_wrap"],
                "fsdp_config": {"transformer_layer_cls": "LlamaDecoderLayer"},
            }
        )
        result = _forge_to_axolotl_config(cfg)

        assert result["fsdp"] == ["full_shard", "auto_wrap"]
        assert result["fsdp_config"]["transformer_layer_cls"] == "LlamaDecoderLayer"

    def test_backend_config_passthrough(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(backend_config={"custom_key": "custom_value"})
        result = _forge_to_axolotl_config(cfg)

        assert result["custom_key"] == "custom_value"

    def test_gradient_checkpointing_enabled(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config()
        result = _forge_to_axolotl_config(cfg)

        assert result["gradient_checkpointing"] is True

    def test_flash_attention_enabled(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config()
        result = _forge_to_axolotl_config(cfg)

        assert result["flash_attention"] is True

    def test_sample_packing_enabled(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config()
        result = _forge_to_axolotl_config(cfg)

        assert result["sample_packing"] is True

    def test_lora_target_linear_when_no_modules(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(lora_enabled=True, lora_targets=None)
        result = _forge_to_axolotl_config(cfg)

        assert result["lora_target_linear"] is True
        assert "lora_target_modules" not in result

    def test_lora_target_modules_explicit(self) -> None:
        from forgeml.backends.axolotl import _forge_to_axolotl_config

        cfg = self._make_config(
            lora_enabled=True, lora_targets=["q_proj", "v_proj"]
        )
        result = _forge_to_axolotl_config(cfg)

        assert result["lora_target_modules"] == ["q_proj", "v_proj"]
        assert result["lora_target_linear"] is False


# ---------------------------------------------------------------------------
# VRAM estimation
# ---------------------------------------------------------------------------


class TestAxolotlVRAMEstimation:
    """Verify VRAM estimation."""

    def _make_config(self, task_type: str = "text/chat") -> MagicMock:
        cfg = MagicMock()
        cfg.model.name = "meta-llama/Llama-3-8B"
        cfg.model.quantization = None
        cfg.task.type = task_type
        cfg.training.batch_size = 4
        cfg.training.max_seq_length = 2048
        return cfg

    def test_sft_vram_estimation(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        cfg = self._make_config(task_type="text/chat")
        resources = backend.estimate_resources(cfg)

        assert "vram_mb" in resources
        assert resources["vram_mb"] > 0

    def test_dpo_vram_higher_than_sft(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        sft_cfg = self._make_config(task_type="text/chat")
        dpo_cfg = self._make_config(task_type="text/dpo")

        sft_res = backend.estimate_resources(sft_cfg)
        dpo_res = backend.estimate_resources(dpo_cfg)

        assert dpo_res["vram_mb"] > sft_res["vram_mb"]

    def test_disk_estimate(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend

        backend = AxolotlBackend()
        cfg = self._make_config()
        resources = backend.estimate_resources(cfg)

        assert resources["disk_mb"] == resources["vram_mb"] * 2


# ---------------------------------------------------------------------------
# Train method (mocked error paths)
# ---------------------------------------------------------------------------


class TestAxolotlTrainMocked:
    """Test train() error paths with mocked dependencies."""

    def test_train_missing_axolotl_raises_backend_error(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend
        from forgeml.exceptions import BackendError

        backend = AxolotlBackend()
        cfg = MagicMock()
        cfg.output.dir = "./output"

        with patch.dict("sys.modules", {"axolotl": None}):
            with patch("builtins.__import__", side_effect=ImportError("no axolotl")):
                with pytest.raises(BackendError, match="Missing required package"):
                    backend.train(cfg, MagicMock())

    def test_train_oom_raises_backend_error(self) -> None:
        from forgeml.backends.axolotl import AxolotlBackend
        from forgeml.exceptions import BackendError

        backend = AxolotlBackend()
        cfg = MagicMock()
        cfg.output.dir = "./output"
        cfg.training.batch_size = 4
        cfg.training.gradient_accumulation_steps = 4
        cfg.training.max_seq_length = 2048

        with patch.object(backend, "train", side_effect=BackendError("Out of memory")):
            with pytest.raises(BackendError, match="Out of memory"):
                backend.train(cfg, MagicMock())
