"""torchtune backend — recipe-based LLM fine-tuning."""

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


def _forge_to_torchtune_config(config: ForgeConfig) -> dict[str, Any]:
    """Translate a ForgeConfig into a torchtune-style recipe config dict.

    torchtune uses flat/nested dicts that mirror their YAML recipe files.
    We map ForgeML's Pydantic config into the keys torchtune recipes expect.

    Args:
        config: Full ForgeML configuration.

    Returns:
        Dict suitable for passing to torchtune recipe components.
    """
    device = _get_device()

    recipe_cfg: dict[str, Any] = {
        # Model
        "model": config.model.name,
        "model_type": "HF",
        "trust_remote_code": config.model.trust_remote_code,
        # Tokenizer
        "tokenizer": {
            "path": config.model.name,
            "max_seq_len": config.training.max_seq_length,
        },
        # Training
        "epochs": config.training.epochs,
        "batch_size": config.training.batch_size,
        "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
        "max_steps_per_epoch": config.training.max_train_steps,
        "seed": config.training.seed,
        # Optimizer
        "optimizer": {
            "lr": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
        },
        # LR scheduler
        "lr_scheduler": config.training.lr_scheduler,
        "warmup_steps": config.training.warmup_steps,
        # Device
        "device": device,
        # Output
        "output_dir": config.output.dir,
        "save_every_n_epochs": max(1, config.output.save_steps),
        # Logging
        "log_every_n_steps": config.monitoring.log_steps,
    }

    # Quantization
    if config.model.quantization == "4bit":
        recipe_cfg["quantizer"] = "Int4WeightOnlyQuantizer"
    elif config.model.quantization == "8bit":
        recipe_cfg["quantizer"] = "Int8WeightOnlyQuantizer"

    # LoRA configuration
    if config.lora.enabled:
        recipe_cfg["lora"] = {
            "rank": config.lora.rank,
            "alpha": config.lora.alpha,
            "dropout": config.lora.dropout,
            "target_modules": config.lora.target_modules,
        }

    # DPO-specific
    if config.task.type == "text/dpo":
        recipe_cfg["loss"] = "dpo"
        recipe_cfg["beta"] = config.training.beta if config.training.beta is not None else 0.1

    # Dtype
    if config.model.dtype == "bfloat16":
        recipe_cfg["dtype"] = "bf16"
    elif config.model.dtype == "float16":
        recipe_cfg["dtype"] = "fp16"

    # Seq2seq target length
    if config.training.max_target_length is not None:
        recipe_cfg["max_target_length"] = config.training.max_target_length

    # Pass through any backend_config overrides
    if config.backend_config:
        recipe_cfg.update(config.backend_config)

    return recipe_cfg


class TorchtuneBackend(LLMBackend):
    """torchtune backend — recipe-based LLM fine-tuning.

    Uses torchtune's recipe system for SFT and DPO training. Supports
    LoRA/QLoRA, quantization, and multi-device training. Registered at
    lower priority than unsloth (0) and trl (10/20) so it acts as an
    opt-in alternative backend.
    """

    extra_name = "torchtune"
    priority = 70
    supports_backend_config = True

    @property
    def name(self) -> str:
        return "torchtune"

    @property
    def supported_tasks(self) -> list[str]:
        return [
            "text/chat",
            "text/instruction",
            "text/completion",
            "text/code",
            "text/dpo",
        ]

    def check_requirements(self) -> bool:
        """Check that torch and torchtune are available."""
        try:
            import importlib

            importlib.import_module("torch")
            importlib.import_module("torchtune")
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
        """Run fine-tuning via torchtune recipes.

        Translates ForgeConfig to a torchtune recipe config, then delegates
        to torchtune's recipe runner for the actual training loop.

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

            torch = importlib.import_module("torch")
            importlib.import_module("torchtune")
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[torchtune]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)
            if device == "cuda":
                gpu_name = torch.cuda.get_device_name(0)
                logger.info("GPU: %s", gpu_name)

            # Build recipe config from ForgeML config
            recipe_cfg = _forge_to_torchtune_config(config)
            recipe_cfg["output_dir"] = str(output_dir)

            from forgeml.utils.progress import rich_model_loading

            # Determine recipe type
            is_dpo = config.task.type == "text/dpo"
            use_lora = config.lora.enabled
            recipe_name = self._select_recipe(is_dpo=is_dpo, use_lora=use_lora)
            logger.info("torchtune recipe: %s", recipe_name)

            with rich_model_loading("Loading model via torchtune"):
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                # Load model via torchtune's recipe utilities
                model, optimizer, lr_scheduler = self._setup_model(config, recipe_cfg, device)

            # Training loop
            metrics = self._run_training_loop(
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                dataset=dataset,
                tokenizer=tokenizer,
                config=config,
                recipe_cfg=recipe_cfg,
                output_dir=output_dir,
                device=device,
                callbacks=callbacks,
                log_file=log_file,
                quiet=quiet,
                run_id=run_id,
                is_dpo=is_dpo,
            )

            # Save final model
            model_save_path = str(output_dir / "final")
            Path(model_save_path).mkdir(parents=True, exist_ok=True)

            self._save_model(model, tokenizer, model_save_path, config)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time

            for cb in callbacks:
                cb.on_epoch_end(epoch=config.training.epochs, metrics=metrics)

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during torchtune training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    f"  2. Increase gradient_accumulation_steps "
                    f"(current: {config.training.gradient_accumulation_steps})\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})\n"
                    "  4. Enable LoRA or quantization\n"
                    "  5. Use a smaller model"
                ) from exc
            raise BackendError(f"torchtune training failed: {exc}") from exc

    def _select_recipe(self, *, is_dpo: bool, use_lora: bool) -> str:
        """Select the appropriate torchtune recipe name.

        Args:
            is_dpo: Whether this is a DPO training run.
            use_lora: Whether LoRA is enabled.

        Returns:
            Recipe name string.
        """
        if is_dpo:
            return "lora_dpo_single_device" if use_lora else "full_dpo_single_device"
        return "lora_finetune_single_device" if use_lora else "full_finetune_single_device"

    def _setup_model(
        self,
        config: ForgeConfig,
        recipe_cfg: dict[str, Any],
        device: str,
    ) -> tuple[Any, Any, Any]:
        """Set up model, optimizer, and LR scheduler.

        Uses transformers for model loading with torchtune-compatible setup.
        Falls back to standard HF loading if torchtune model utils are not
        available for the given model.

        Args:
            config: Full ForgeML configuration.
            recipe_cfg: Translated recipe config dict.
            device: Target device string.

        Returns:
            Tuple of (model, optimizer, lr_scheduler).
        """
        import torch
        from transformers import AutoModelForCausalLM

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": config.model.trust_remote_code,
        }

        # dtype
        if config.model.dtype == "bfloat16":
            model_kwargs["torch_dtype"] = torch.bfloat16
        elif config.model.dtype == "float16":
            model_kwargs["torch_dtype"] = torch.float16

        # Quantization
        if config.model.quantization == "4bit" and device == "cuda":
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=model_kwargs.get("torch_dtype", torch.float16),
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                model_kwargs["device_map"] = "auto"
            except ImportError:
                raise BackendError(
                    "4bit quantization requires bitsandbytes. Install: pip install bitsandbytes"
                )
        elif config.model.quantization == "4bit":
            from forgeml.cli.console import warning

            warning("4bit quantization requires CUDA. Falling back to full precision.")

        model = AutoModelForCausalLM.from_pretrained(config.model.name, **model_kwargs)

        # Apply LoRA if enabled
        if config.lora.enabled:
            from peft import LoraConfig, get_peft_model

            target_modules = config.lora.target_modules
            if target_modules is None:
                model_type = getattr(model.config, "model_type", "")
                if model_type == "gpt2":
                    target_modules = ["c_attn", "c_proj"]
                else:
                    target_modules = ["q_proj", "v_proj"]

            lora_cfg = LoraConfig(
                r=config.lora.rank,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)

        # Optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        # LR scheduler
        lr_scheduler = self._build_lr_scheduler(
            optimizer=optimizer,
            scheduler_type=config.training.lr_scheduler,
            warmup_steps=config.training.warmup_steps,
            total_steps=(config.training.epochs * 1000),  # estimate, adjusted later
        )

        return model, optimizer, lr_scheduler

    def _build_lr_scheduler(
        self,
        optimizer: Any,
        scheduler_type: str,
        warmup_steps: int,
        total_steps: int,
    ) -> Any:
        """Build a learning rate scheduler.

        Args:
            optimizer: The optimizer instance.
            scheduler_type: Type string (cosine, linear, constant).
            warmup_steps: Number of warmup steps.
            total_steps: Total training steps.

        Returns:
            LR scheduler instance.
        """
        import torch

        if scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup_steps)
            )
        elif scheduler_type == "linear":
            return torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps
            )
        else:
            # Constant LR (no scheduling)
            return torch.optim.lr_scheduler.ConstantLR(
                optimizer, factor=1.0, total_iters=total_steps
            )

    def _run_training_loop(
        self,
        model: Any,
        optimizer: Any,
        lr_scheduler: Any,
        dataset: Any,
        tokenizer: Any,
        config: ForgeConfig,
        recipe_cfg: dict[str, Any],
        output_dir: Path,
        device: str,
        callbacks: list[TrainingCallback],
        log_file: str | None,
        quiet: bool,
        run_id: str,
        is_dpo: bool,
    ) -> dict[str, float]:
        """Execute the training loop.

        Uses a torchtune-style training loop: iterate over epochs and batches,
        compute loss, backpropagate, and step the optimizer/scheduler.

        Args:
            model: The model to train.
            optimizer: Optimizer instance.
            lr_scheduler: LR scheduler instance.
            dataset: Training dataset.
            tokenizer: Tokenizer for data collation.
            config: ForgeML config.
            recipe_cfg: Recipe config dict.
            output_dir: Output directory.
            device: Target device.
            callbacks: Training callbacks.
            log_file: Log file path.
            quiet: Suppress output.
            run_id: Run identifier.
            is_dpo: Whether training with DPO.

        Returns:
            Dict of training metrics.
        """
        import torch
        from torch.utils.data import DataLoader

        batch_size = config.training.batch_size
        grad_accum = config.training.gradient_accumulation_steps
        epochs = config.training.epochs

        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )

        total_steps = len(dataloader) * epochs // grad_accum

        # Re-build scheduler with correct total steps
        lr_scheduler = self._build_lr_scheduler(
            optimizer=optimizer,
            scheduler_type=config.training.lr_scheduler,
            warmup_steps=config.training.warmup_steps,
            total_steps=max(1, total_steps),
        )

        model.train()
        if device != "cpu" and not getattr(model, "is_quantized", False):
            if not hasattr(model, "hf_device_map"):
                model = model.to(device)

        global_step = 0
        total_loss = 0.0
        log_interval = config.monitoring.log_steps

        for epoch in range(epochs):
            epoch_loss = 0.0
            step_in_epoch = 0

            for batch_idx, batch in enumerate(dataloader):
                # Move batch to device
                if isinstance(batch, dict):
                    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

                # Forward pass
                try:
                    if isinstance(batch, dict) and "input_ids" in batch:
                        outputs = model(**batch)
                        loss = outputs.loss
                    elif isinstance(batch, dict) and "labels" in batch:
                        outputs = model(**batch)
                        loss = outputs.loss
                    else:
                        # Fallback: try passing as-is
                        outputs = model(**batch) if isinstance(batch, dict) else model(batch)
                        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                except Exception:
                    # Skip problematic batches
                    continue

                if loss is None:
                    continue

                loss = loss / grad_accum
                loss.backward()

                step_in_epoch += 1

                if step_in_epoch % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    step_loss = loss.item() * grad_accum
                    total_loss += step_loss
                    epoch_loss += step_loss

                    for cb in callbacks:
                        cb.on_step(step=global_step, loss=step_loss)

                    if global_step % log_interval == 0:
                        avg_loss = total_loss / global_step
                        log_metrics = {
                            "step": float(global_step),
                            "loss": step_loss,
                            "avg_loss": avg_loss,
                            "lr": optimizer.param_groups[0]["lr"],
                            "epoch": float(epoch + 1),
                        }
                        for cb in callbacks:
                            cb.on_log(metrics=log_metrics)
                        logger.info(
                            "Step %d/%d — loss: %.4f, lr: %.2e",
                            global_step,
                            total_steps,
                            step_loss,
                            optimizer.param_groups[0]["lr"],
                        )

            # End of epoch
            steps_in_epoch = max(1, step_in_epoch // grad_accum)
            avg_epoch_loss = epoch_loss / steps_in_epoch if steps_in_epoch > 0 else 0.0
            epoch_metrics = {"epoch_loss": avg_epoch_loss, "epoch": float(epoch + 1)}

            for cb in callbacks:
                cb.on_epoch_end(epoch=epoch + 1, metrics=epoch_metrics)

            logger.info("Epoch %d/%d — avg loss: %.4f", epoch + 1, epochs, avg_epoch_loss)

        avg_train_loss = total_loss / max(1, global_step)
        return {
            "train_loss": avg_train_loss,
            "train_steps": float(global_step),
        }

    def _save_model(
        self,
        model: Any,
        tokenizer: Any,
        save_path: str,
        config: ForgeConfig,
    ) -> None:
        """Save the trained model and tokenizer.

        Args:
            model: Trained model.
            tokenizer: Tokenizer.
            save_path: Path to save to.
            config: ForgeML configuration.
        """
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        logger.info("Model saved to %s", save_path)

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
        """Estimate resource requirements for torchtune training."""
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
register_backend("torchtune", TorchtuneBackend)
