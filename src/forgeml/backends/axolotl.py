"""Axolotl backend — config-driven LLM fine-tuning with DeepSpeed/FSDP support."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import LLMBackend, _check_gguf_model_name
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


def _get_device() -> str:
    """Detect the best available device."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _forge_to_axolotl_config(config: ForgeConfig) -> dict[str, Any]:
    """Translate a ForgeConfig into an Axolotl-style YAML config dict.

    Axolotl uses a flat YAML config with specific key naming conventions.
    We map ForgeML's Pydantic config into the keys Axolotl expects.

    Args:
        config: Full ForgeML configuration.

    Returns:
        Dict suitable for writing as an Axolotl YAML config.
    """
    ax_cfg: dict[str, Any] = {
        # Model
        "base_model": config.model.name,
        "model_type": "AutoModelForCausalLM",
        "trust_remote_code": config.model.trust_remote_code,
        # Tokenizer
        "tokenizer_type": "AutoTokenizer",
        "sequence_len": config.training.max_seq_length,
        # Training
        "num_epochs": config.training.epochs,
        "micro_batch_size": config.training.batch_size,
        "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
        "learning_rate": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "warmup_steps": config.training.warmup_steps,
        "lr_scheduler": config.training.lr_scheduler,
        "seed": config.training.seed,
        # Output
        "output_dir": config.output.dir,
        "save_steps": config.output.save_steps,
        "save_total_limit": config.output.save_total_limit,
        # Logging
        "logging_steps": config.monitoring.log_steps,
        # Misc
        "gradient_checkpointing": True,
        "flash_attention": True,
        "sample_packing": True,
    }

    # Dataset configuration
    dataset_cfg: dict[str, Any] = {"type": "alpaca"}
    if config.dataset.name:
        dataset_cfg["path"] = config.dataset.name
    elif config.dataset.path:
        dataset_cfg["path"] = config.dataset.path
    if config.dataset.subset:
        dataset_cfg["name"] = config.dataset.subset
    if config.dataset.split:
        dataset_cfg["split"] = config.dataset.split
    ax_cfg["datasets"] = [dataset_cfg]

    # Task-specific dataset type mapping
    task_type = config.task.type
    _task_dataset_type: dict[str, str] = {
        "text/chat": "sharegpt",
        "text/instruction": "alpaca",
        "text/completion": "completion",
        "text/code": "alpaca",
        "text/dpo": "alpaca",
        "text/ner": "completion",
        "text/summarization": "completion",
        "text/translation": "completion",
        "text/qa": "completion",
    }
    if task_type in _task_dataset_type:
        ax_cfg["datasets"][0]["type"] = _task_dataset_type[task_type]

    # DPO-specific
    if task_type == "text/dpo":
        ax_cfg["rl"] = "dpo"
        ax_cfg["dpo_beta"] = config.training.beta if config.training.beta is not None else 0.1

    # RLHF-specific
    if task_type == "text/rlhf":
        ax_cfg["rl"] = "ppo"

    # Quantization
    if config.model.quantization == "4bit":
        ax_cfg["load_in_4bit"] = True
        ax_cfg["bnb_4bit_quant_type"] = "nf4"
        ax_cfg["bnb_4bit_use_double_quant"] = True
    elif config.model.quantization == "8bit":
        ax_cfg["load_in_8bit"] = True

    # LoRA / QLoRA
    if config.lora.enabled:
        ax_cfg["adapter"] = "qlora" if config.model.quantization == "4bit" else "lora"
        ax_cfg["lora_r"] = config.lora.rank
        ax_cfg["lora_alpha"] = config.lora.alpha
        ax_cfg["lora_dropout"] = config.lora.dropout
        if config.lora.target_modules:
            ax_cfg["lora_target_modules"] = config.lora.target_modules
        ax_cfg["lora_target_linear"] = config.lora.target_modules is None

    # Dtype
    if config.model.dtype == "bfloat16":
        ax_cfg["bf16"] = True
    elif config.model.dtype == "float16":
        ax_cfg["fp16"] = True

    # Seq2seq target length
    if config.training.max_target_length is not None:
        ax_cfg["max_target_length"] = config.training.max_target_length

    # TensorBoard
    if config.monitoring.tensorboard:
        ax_cfg["use_tensorboard"] = True
        if config.monitoring.log_dir:
            ax_cfg["tensorboard_dir"] = config.monitoring.log_dir

    # DeepSpeed / FSDP from backend_config
    if config.backend_config:
        if "deepspeed" in config.backend_config:
            ax_cfg["deepspeed"] = config.backend_config["deepspeed"]
        if "fsdp" in config.backend_config:
            ax_cfg["fsdp"] = config.backend_config["fsdp"]
            ax_cfg["fsdp_config"] = config.backend_config.get("fsdp_config", {})
        # Pass through remaining overrides
        for key, val in config.backend_config.items():
            if key not in ("deepspeed", "fsdp", "fsdp_config"):
                ax_cfg[key] = val

    return ax_cfg


class AxolotlBackend(LLMBackend):
    """Axolotl backend — config-driven LLM fine-tuning.

    Axolotl is a popular LLM fine-tuning toolkit that supports a wide range
    of training methods, models, and parallelism strategies (DeepSpeed, FSDP).
    Registered at lower priority than unsloth/trl/torchtune so it acts as an
    opt-in alternative.
    """

    extra_name = "axolotl"
    priority = 80
    supports_backend_config = True

    @property
    def name(self) -> str:
        return "axolotl"

    @property
    def supported_tasks(self) -> list[str]:
        return [
            "text/chat",
            "text/instruction",
            "text/completion",
            "text/code",
            "text/dpo",
            "text/rlhf",
            "text/kto",
            "text/orpo",
            "text/ner",
            "text/summarization",
            "text/translation",
            "text/qa",
        ]

    def check_requirements(self) -> bool:
        """Check that torch and axolotl are available."""
        try:
            import importlib

            importlib.import_module("torch")
            importlib.import_module("axolotl")
            return True
        except ImportError:
            return False

    def train(
        self,
        config: ForgeConfig,
        dataset: Any,
        callbacks: list[TrainingCallback] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
        baseline: bool = False,
        val_dataset: Any | None = None,
    ) -> TrainResult:
        """Run fine-tuning via Axolotl.

        Translates ForgeConfig to an Axolotl config, writes it to a temp YAML,
        then invokes Axolotl's training pipeline.

        Args:
            config: Full ForgeML configuration.
            dataset: Pre-processed HuggingFace dataset.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier. Generated if not provided.
            baseline: If True, evaluate before training for baseline metrics.

        Returns:
            TrainResult with model path and metrics.

        Raises:
            BackendError: On training failure or missing dependencies.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        # Reject GGUF model repos early
        _check_gguf_model_name(config.model.name)

        try:
            import importlib

            importlib.import_module("torch")
            importlib.import_module("axolotl")
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[axolotl]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            # Build Axolotl config
            ax_cfg = _forge_to_axolotl_config(config)
            ax_cfg["output_dir"] = str(output_dir)

            # Write Axolotl config YAML
            import yaml

            ax_config_path = output_dir / "axolotl_config.yaml"
            ax_config_path.write_text(
                yaml.dump(ax_cfg, default_flow_style=False, sort_keys=False),
                encoding="utf-8",
            )
            logger.info("Axolotl config written to: %s", ax_config_path)

            # Import and run Axolotl training
            from axolotl.cli import train as axolotl_train

            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Training with Axolotl"):
                axolotl_train(config=str(ax_config_path))

            # Collect metrics from Axolotl output
            metrics: dict[str, float] = {}
            trainer_state_path = output_dir / "trainer_state.json"
            if trainer_state_path.exists():
                import json

                try:
                    state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
                    log_history = state.get("log_history", [])
                    if log_history:
                        last_entry = log_history[-1]
                        if "loss" in last_entry:
                            metrics["train_loss"] = float(last_entry["loss"])
                        if "learning_rate" in last_entry:
                            metrics["learning_rate"] = float(last_entry["learning_rate"])
                    metrics["train_steps"] = float(state.get("global_step", 0))
                except Exception:
                    pass

            # Determine model save path
            model_save_path = str(output_dir / "final")
            if not Path(model_save_path).exists():
                # Axolotl may save directly to output_dir
                model_save_path = str(output_dir)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time

            for cb in callbacks:
                cb.on_epoch_end(epoch=config.training.epochs, metrics=metrics)

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir), str(ax_config_path)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during Axolotl training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    f"  2. Increase gradient_accumulation_steps "
                    f"(current: {config.training.gradient_accumulation_steps})\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})\n"
                    "  4. Enable gradient_checkpointing\n"
                    "  5. Use DeepSpeed ZeRO-3 via backend_config"
                ) from exc
            raise BackendError(f"Axolotl training failed: {exc}") from exc

    def merge_lora(self, model_path: str, output_path: str) -> str:
        """Merge LoRA adapters into the base model."""
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_path)
            base_model = AutoModelForCausalLM.from_pretrained(model_path)
            model = PeftModel.from_pretrained(base_model, model_path)
            merged = model.merge_and_unload()

            Path(output_path).mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(output_path)
            tokenizer.save_pretrained(output_path)
            return output_path
        except Exception as exc:
            raise BackendError(f"LoRA merge failed: {exc}") from exc

    def get_tokenizer(self, config: ForgeConfig) -> Any:
        """Load the tokenizer for the configured model."""
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                config.model.name,
                trust_remote_code=config.model.trust_remote_code,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            return tokenizer
        except Exception as exc:
            raise BackendError(f"Failed to load tokenizer: {exc}") from exc

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for Axolotl training."""
        from forgeml.backends.base import estimate_llm_vram_mb

        ref_factor = 2.0 if config.task.type == "text/dpo" else 1.0
        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
            ref_model_factor=ref_factor,
            lora_enabled=config.lora.enabled,
        )
        return {
            "vram_mb": vram_mb,
            "disk_mb": vram_mb * 2,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("axolotl", AxolotlBackend)
