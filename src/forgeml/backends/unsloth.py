"""Unsloth backend — SFT + QLoRA training for NVIDIA GPUs."""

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


class UnslothBackend(LLMBackend):
    """Unsloth SFT + QLoRA backend for NVIDIA GPUs."""

    extra_name = "unsloth"
    priority = 0

    @property
    def name(self) -> str:
        return "unsloth"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction", "text/completion", "text/code"]

    def check_requirements(self) -> bool:
        """Check that unsloth, torch with CUDA, and trl are available."""
        try:
            import importlib

            importlib.import_module("unsloth")
            importlib.import_module("torch")
            importlib.import_module("trl")
            import torch

            return torch.cuda.is_available()
        except (ImportError, NotImplementedError):
            # NotImplementedError is raised by unsloth when no GPU is found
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
        """Run SFT training with Unsloth + QLoRA.

        Args:
            config: Full ForgeML configuration.
            dataset: Pre-processed HuggingFace dataset.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs as JSONL.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier. Generated if not provided.
            baseline: If True, evaluate before training to capture baseline metrics.
            val_dataset: Optional validation dataset for evaluation during training.

        Returns:
            TrainResult with model path and metrics.

        Raises:
            BackendError: On training failure or OOM.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        # Unpack dict dataset (train/val keys) if returned by loader
        if isinstance(dataset, dict):
            val_dataset = val_dataset or dataset.get("val")
            dataset = dataset["train"]

        # Reject GGUF model repos early
        _check_gguf_model_name(config.model.name)

        try:
            from transformers import TrainingArguments
            from trl import SFTTrainer
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[unsloth]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Notify callbacks
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            # Load model with Unsloth
            load_in_4bit = config.model.quantization == "4bit"
            max_seq_length = config.training.max_seq_length
            dtype = None
            if config.model.dtype == "float16":
                import torch

                dtype = torch.float16
            elif config.model.dtype == "bfloat16":
                import torch

                dtype = torch.bfloat16

            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading model with Unsloth"):
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=config.model.name,
                    max_seq_length=max_seq_length,
                    dtype=dtype,
                    load_in_4bit=load_in_4bit,
                    trust_remote_code=config.model.trust_remote_code,
                )

            # Apply LoRA
            if config.lora.enabled:
                target_modules = config.lora.target_modules or [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=config.lora.rank,
                    lora_alpha=config.lora.alpha,
                    lora_dropout=config.lora.dropout,
                    target_modules=target_modules,
                    bias="none",
                    use_gradient_checkpointing="unsloth",
                )

            # Eval strategy: use config value, or default to "epoch" when eval data exists
            eval_strategy = "no"
            eval_steps_val = None
            if val_dataset is not None:
                eval_strategy = config.training.eval_strategy or "epoch"
                eval_steps_val = config.training.eval_steps

            # Build training arguments
            training_args_kwargs: dict[str, Any] = {
                "output_dir": str(output_dir),
                "num_train_epochs": config.training.epochs,
                "per_device_train_batch_size": config.training.batch_size,
                "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                "learning_rate": config.training.learning_rate,
                "weight_decay": config.training.weight_decay,
                "warmup_steps": config.training.warmup_steps,
                "lr_scheduler_type": config.training.lr_scheduler,
                "fp16": config.training.fp16,
                "bf16": config.training.bf16,
                "logging_steps": config.monitoring.log_steps,
                "save_steps": config.output.save_steps,
                "save_total_limit": config.output.save_total_limit,
                "seed": config.training.seed,
                "report_to": ["tensorboard"] if config.monitoring.tensorboard else [],
                "logging_dir": config.monitoring.log_dir or str(output_dir / "logs"),
                "eval_strategy": eval_strategy,
            }
            if eval_steps_val is not None:
                training_args_kwargs["eval_steps"] = eval_steps_val

            training_args = TrainingArguments(**training_args_kwargs)

            # Create SFT trainer
            trainer_kwargs: dict[str, Any] = {
                "model": model,
                "tokenizer": tokenizer,
                "train_dataset": dataset,
                "args": training_args,
                "max_seq_length": max_seq_length,
            }
            if val_dataset is not None:
                trainer_kwargs["eval_dataset"] = val_dataset
            trainer = SFTTrainer(**trainer_kwargs)

            # Baseline evaluation (before training)
            # Prefer val_dataset; fall back to a subset of training data
            eval_data_for_baseline = val_dataset
            if eval_data_for_baseline is None:
                eval_data_for_baseline = dataset.select(range(min(200, len(dataset))))

            baseline_metrics: dict[str, float] = {}
            if baseline:
                try:
                    _base_eval = trainer.evaluate(eval_dataset=eval_data_for_baseline)
                    baseline_metrics = {
                        k: float(v) for k, v in _base_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass  # Skip baseline if evaluation fails

            # Train
            train_output = trainer.train()

            # Post-training evaluation (always run when val_dataset exists)
            trained_eval: dict[str, float] = {}
            if baseline or val_dataset is not None:
                try:
                    _trained_eval = trainer.evaluate(eval_dataset=eval_data_for_baseline)
                    trained_eval = {
                        k: float(v) for k, v in _trained_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass

            # Save final model
            model_save_path = str(output_dir / "final")
            trainer.save_model(model_save_path)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            # Merge LoRA if configured
            merged_path = model_save_path
            if config.lora.enabled:
                merged_path = str(output_dir / "merged")
                self.merge_lora(model_save_path, merged_path)

            duration = time.time() - start_time
            metrics = {
                "train_loss": train_output.training_loss,
                "train_steps": float(train_output.global_step),
            }
            # Capture eval_loss from training log history (computed during eval_strategy epochs)
            if hasattr(trainer, "state") and hasattr(trainer.state, "log_history"):
                for entry in reversed(trainer.state.log_history):
                    if "eval_loss" in entry and isinstance(entry["eval_loss"], (int, float)):
                        metrics.setdefault("eval_loss", float(entry["eval_loss"]))
                        break
            metrics.update(trained_eval)

            for cb in callbacks:
                cb.on_epoch_end(epoch=config.training.epochs, metrics=metrics)

            return TrainResult(
                model_path=merged_path,
                metrics=metrics,
                baseline_metrics=baseline_metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() or "CUDA out of memory" in str(exc):
                raise BackendError(
                    "GPU out of memory during training. Try:\n"
                    "  1. Reduce batch_size (current: "
                    f"{config.training.batch_size})\n"
                    "  2. Increase gradient_accumulation_steps (current: "
                    f"{config.training.gradient_accumulation_steps})\n"
                    "  3. Reduce max_seq_length (current: "
                    f"{config.training.max_seq_length})\n"
                    "  4. Enable 4-bit quantization: model.quantization = '4bit'"
                ) from exc
            raise BackendError(f"Training failed: {exc}") from exc

    def merge_lora(self, model_path: str, output_path: str) -> str:
        """Merge LoRA adapters into the base model."""
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path,
                load_in_4bit=False,
            )
            model.save_pretrained_merged(output_path, tokenizer, save_method="merged_16bit")
            return output_path
        except Exception as exc:
            raise BackendError(f"LoRA merge failed: {exc}") from exc

    def get_tokenizer(self, config: ForgeConfig) -> Any:
        """Load the tokenizer for the configured model."""
        try:
            from unsloth import FastLanguageModel

            _, tokenizer = FastLanguageModel.from_pretrained(
                model_name=config.model.name,
                max_seq_length=config.training.max_seq_length,
                load_in_4bit=False,
            )
            return tokenizer
        except Exception as exc:
            raise BackendError(f"Failed to load tokenizer: {exc}") from exc

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate VRAM and disk requirements."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
            lora_enabled=config.lora.enabled,
        )
        return {
            "vram_mb": vram_mb,
            "disk_mb": vram_mb * 2,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("unsloth", UnslothBackend)
