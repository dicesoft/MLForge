"""TRL backends — SFT and DPO training (CPU/MPS/CUDA)."""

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


class TRLSFTBackend(LLMBackend):
    """TRL SFT backend — works on CPU, MPS, and CUDA."""

    extra_name = "trl"
    priority = 10

    @property
    def name(self) -> str:
        return "trl"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction", "text/completion", "text/code"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and trl are available."""
        try:
            import importlib

            importlib.import_module("torch")
            importlib.import_module("transformers")
            importlib.import_module("trl")
            return True
        except ImportError:
            return False

    def _get_device(self) -> str:
        """Detect the best available device."""
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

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
        """Run SFT training with TRL.

        Args:
            config: Full ForgeML configuration.
            dataset: Pre-processed HuggingFace dataset.
            callbacks: Optional training callbacks.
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

        # Reject GGUF model repos early (they lack tokenizer/weight files)
        _check_gguf_model_name(config.model.name)

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
            from trl import SFTTrainer
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[trl]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = self._get_device()
            logger.info("Training device: %s", device)
            if device == "cuda":
                import torch

                gpu_name = torch.cuda.get_device_name(0)
                logger.info("GPU: %s", gpu_name)

            # Load tokenizer and model
            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading model and tokenizer"):
                tokenizer = AutoTokenizer.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model_kwargs: dict[str, Any] = {
                    "trust_remote_code": config.model.trust_remote_code,
                }
                if config.model.dtype == "float16":
                    import torch

                    model_kwargs["torch_dtype"] = torch.float16
                elif config.model.dtype == "bfloat16":
                    import torch

                    model_kwargs["torch_dtype"] = torch.bfloat16

                # 4bit quantization via bitsandbytes
                if config.model.quantization == "4bit":
                    if device != "cuda":
                        from forgeml.cli.console import warning

                        warning("4bit quantization requires CUDA. Falling back to full precision.")
                    else:
                        try:
                            import torch
                            from transformers import BitsAndBytesConfig

                            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_compute_dtype=model_kwargs.get(
                                    "torch_dtype", torch.float16
                                ),
                                bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True,
                            )
                            model_kwargs["device_map"] = "auto"
                        except ImportError:
                            raise BackendError(
                                "4bit quantization requires bitsandbytes. "
                                "Install: pip install bitsandbytes"
                            )

                model = AutoModelForCausalLM.from_pretrained(
                    config.model.name,
                    **model_kwargs,
                )

            # Apply LoRA if enabled
            if config.lora.enabled:
                from peft import LoraConfig, get_peft_model

                target_modules = config.lora.target_modules
                if target_modules is None:
                    # Auto-detect target modules based on model architecture
                    model_type = getattr(model.config, "model_type", "")
                    if model_type == "gpt2":
                        # GPT-2 uses c_attn and c_proj for attention
                        target_modules = ["c_attn", "c_proj"]
                    else:
                        # Default for most LLaMA-style models
                        target_modules = ["q_proj", "v_proj"]

                lora_config = LoraConfig(
                    r=config.lora.rank,
                    lora_alpha=config.lora.alpha,
                    lora_dropout=config.lora.dropout,
                    target_modules=target_modules,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lora_config)

            # Training arguments
            use_fp16 = config.training.fp16 and device == "cuda"
            use_bf16 = config.training.bf16 and device == "cuda"

            # Calculate total steps for progress bar
            total_steps = (
                len(dataset)
                // (config.training.batch_size * config.training.gradient_accumulation_steps)
            ) * config.training.epochs

            training_args = TrainingArguments(
                output_dir=str(output_dir),
                num_train_epochs=config.training.epochs,
                per_device_train_batch_size=config.training.batch_size,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                warmup_steps=config.training.warmup_steps,
                lr_scheduler_type=config.training.lr_scheduler,
                fp16=use_fp16,
                bf16=use_bf16,
                logging_steps=config.monitoring.log_steps,
                save_steps=config.output.save_steps,
                save_total_limit=config.output.save_total_limit,
                seed=config.training.seed,
                report_to=["tensorboard"] if config.monitoring.tensorboard else [],
                logging_dir=config.monitoring.log_dir or str(output_dir / "logs"),
                use_cpu=(device == "cpu"),
                disable_tqdm=True,  # Disable tqdm, use Rich instead
            )

            # Import Rich callbacks for progress display
            from forgeml.backends.rich_callback import (
                RichProgressCallback,
                RichTrainingSummaryCallback,
            )

            # Calculate total steps for progress display
            steps_per_epoch = len(dataset) // (
                config.training.batch_size * config.training.gradient_accumulation_steps
            )
            total_steps = steps_per_epoch * config.training.epochs

            # Extract hardware monitor from forge callbacks if present
            _hw_monitor = None
            if callbacks:
                from forgeml.monitoring.hardware import HardwareMonitorCallback

                _hw_monitor = next(
                    (cb for cb in callbacks if isinstance(cb, HardwareMonitorCallback)), None
                )

            # Create Rich callbacks
            rich_callbacks = [
                RichProgressCallback(
                    total_steps=total_steps,
                    total_epochs=config.training.epochs,
                    log_file=log_file,
                    quiet=quiet,
                    run_id=run_id,
                    hw_monitor=_hw_monitor,
                ),
                RichTrainingSummaryCallback(run_id=run_id),
            ]

            # Suppress tqdm bars from TRL's internal dataset prep (tokenizing, EOS, etc.)
            from datasets.utils import disable_progress_bars

            disable_progress_bars()

            # Eval strategy: use config value, or default to "epoch" when eval data exists
            eval_strategy = "no"
            eval_steps_val = None
            if val_dataset is not None:
                eval_strategy = config.training.eval_strategy or "epoch"
                eval_steps_val = config.training.eval_steps

            # Create SFT trainer (TRL 0.29+ uses SFTConfig)
            try:
                # TRL 0.29+ API with SFTConfig
                from trl import SFTConfig

                sft_config_kwargs: dict[str, Any] = {
                    "output_dir": str(output_dir),
                    "num_train_epochs": config.training.epochs,
                    "per_device_train_batch_size": config.training.batch_size,
                    "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                    "learning_rate": config.training.learning_rate,
                    "weight_decay": config.training.weight_decay,
                    "warmup_steps": config.training.warmup_steps,
                    "lr_scheduler_type": config.training.lr_scheduler,
                    "fp16": use_fp16,
                    "bf16": use_bf16,
                    "logging_steps": config.monitoring.log_steps,
                    "logging_strategy": "steps",
                    "save_steps": config.output.save_steps,
                    "save_total_limit": config.output.save_total_limit,
                    "seed": config.training.seed,
                    "report_to": ["tensorboard"] if config.monitoring.tensorboard else [],
                    "logging_dir": config.monitoring.log_dir or str(output_dir / "logs"),
                    "use_cpu": (device == "cpu"),
                    "max_length": config.training.max_seq_length,
                    "disable_tqdm": True,
                    "eval_strategy": eval_strategy,
                }
                if eval_steps_val is not None:
                    sft_config_kwargs["eval_steps"] = eval_steps_val

                sft_config = SFTConfig(**sft_config_kwargs)

                trainer_kwargs: dict[str, Any] = {
                    "model": model,
                    "processing_class": tokenizer,
                    "train_dataset": dataset,
                    "args": sft_config,
                    "callbacks": rich_callbacks,
                }
                if val_dataset is not None:
                    trainer_kwargs["eval_dataset"] = val_dataset
                trainer = SFTTrainer(**trainer_kwargs)
            except ImportError:
                # Fallback to older TRL API (< 0.29)
                old_trainer_kwargs: dict[str, Any] = {
                    "model": model,
                    "tokenizer": tokenizer,
                    "train_dataset": dataset,
                    "args": training_args,
                    "max_seq_length": config.training.max_seq_length,
                    "callbacks": rich_callbacks,
                }
                if val_dataset is not None:
                    old_trainer_kwargs["eval_dataset"] = val_dataset
                trainer = SFTTrainer(**old_trainer_kwargs)

            # Remove PrinterCallback that HF Trainer adds when disable_tqdm=True
            # (it prints raw dict metrics to stdout, breaking Rich Live display)
            try:
                from transformers.trainer_callback import PrinterCallback

                trainer.remove_callback(PrinterCallback)
            except (ImportError, ValueError):
                pass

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

            model_save_path = str(output_dir / "final")
            trainer.save_model(model_save_path)
            tokenizer.save_pretrained(model_save_path)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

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
                model_path=model_save_path,
                metrics=metrics,
                baseline_metrics=baseline_metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    f"  2. Increase gradient_accumulation_steps (current:"
                    f"{config.training.gradient_accumulation_steps})\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})\n"
                    "  4. Use a smaller model"
                ) from exc
            raise BackendError(f"Training failed: {exc}") from exc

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
        """Estimate resource requirements."""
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


class TRLDPOBackend(LLMBackend):
    """TRL DPO backend — Direct Preference Optimization."""

    extra_name = "trl"
    priority = 20

    @property
    def name(self) -> str:
        return "trl-dpo"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/dpo"]

    def _get_device(self) -> str:
        """Detect the best available device."""
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and trl are available."""
        try:
            import importlib

            importlib.import_module("torch")
            importlib.import_module("transformers")
            importlib.import_module("trl")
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
        """Run DPO training with TRL.

        Args:
            config: Full ForgeML configuration.
            dataset: Pre-processed dataset with chosen/rejected columns.
            callbacks: Optional training callbacks.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier. Generated if not provided.
            baseline: If True, evaluate before training to capture baseline metrics.
            val_dataset: Optional validation dataset for evaluation during training.

        Returns:
            TrainResult with model path and metrics.

        Raises:
            BackendError: On training failure.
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
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from trl import DPOConfig, DPOTrainer
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[trl]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = self._get_device()
            logger.info("Training device: %s", device)
            if device == "cuda":
                import torch

                gpu_name = torch.cuda.get_device_name(0)
                logger.info("GPU: %s", gpu_name)

            from forgeml.utils.progress import rich_model_loading as _rich_model_loading

            with _rich_model_loading("Loading model and tokenizer"):
                tokenizer = AutoTokenizer.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model_kwargs: dict[str, Any] = {
                    "trust_remote_code": config.model.trust_remote_code,
                }

                # 4bit quantization via bitsandbytes
                if config.model.quantization == "4bit":
                    if device != "cuda":
                        from forgeml.cli.console import warning

                        warning("4bit quantization requires CUDA. Falling back to full precision.")
                    else:
                        try:
                            import torch
                            from transformers import BitsAndBytesConfig

                            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_compute_dtype=torch.float16,
                                bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True,
                            )
                            model_kwargs["device_map"] = "auto"
                        except ImportError:
                            raise BackendError(
                                "4bit quantization requires bitsandbytes. "
                                "Install: pip install bitsandbytes"
                            )

                model = AutoModelForCausalLM.from_pretrained(
                    config.model.name,
                    **model_kwargs,
                )

            # DPO eval strategy: enable when val_dataset exists
            dpo_eval_strategy = "no"
            dpo_eval_steps_val = None
            if val_dataset is not None:
                dpo_eval_strategy = config.training.eval_strategy or "epoch"
                dpo_eval_steps_val = config.training.eval_steps

            # DPO-specific training config
            dpo_config_kwargs: dict[str, Any] = {
                "output_dir": str(output_dir),
                "num_train_epochs": config.training.epochs,
                "per_device_train_batch_size": config.training.batch_size,
                "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                "learning_rate": config.training.learning_rate,
                "weight_decay": config.training.weight_decay,
                "warmup_steps": config.training.warmup_steps,
                "lr_scheduler_type": config.training.lr_scheduler,
                "logging_steps": config.monitoring.log_steps,
                "logging_strategy": "steps",
                "save_steps": config.output.save_steps,
                "seed": config.training.seed,
                "report_to": ["tensorboard"] if config.monitoring.tensorboard else [],
                "logging_dir": config.monitoring.log_dir or str(output_dir / "logs"),
                "beta": config.training.beta if config.training.beta is not None else 0.1,
                "max_length": config.training.max_seq_length,
                "disable_tqdm": True,  # Disable tqdm, use Rich instead
                "eval_strategy": dpo_eval_strategy,
            }
            if dpo_eval_steps_val is not None:
                dpo_config_kwargs["eval_steps"] = dpo_eval_steps_val
            dpo_config = DPOConfig(**dpo_config_kwargs)

            # Rich progress callbacks for DPO
            from forgeml.backends.rich_callback import (
                RichProgressCallback,
                RichTrainingSummaryCallback,
            )

            steps_per_epoch = max(
                1,
                len(dataset)
                // (config.training.batch_size * config.training.gradient_accumulation_steps),
            )
            total_steps = steps_per_epoch * config.training.epochs

            # Extract hardware monitor from forge callbacks if present
            _hw_mon_dpo = None
            if callbacks:
                from forgeml.monitoring.hardware import HardwareMonitorCallback

                _hw_mon_dpo = next(
                    (cb for cb in callbacks if isinstance(cb, HardwareMonitorCallback)), None
                )

            rich_callbacks = [
                RichProgressCallback(
                    total_steps=total_steps,
                    total_epochs=config.training.epochs,
                    log_file=log_file,
                    quiet=quiet,
                    run_id=run_id,
                    hw_monitor=_hw_mon_dpo,
                ),
                RichTrainingSummaryCallback(run_id=run_id),
            ]

            # Suppress tqdm bars from TRL's internal dataset prep
            from datasets.utils import disable_progress_bars

            disable_progress_bars()

            dpo_trainer_kwargs: dict[str, Any] = {
                "model": model,
                "ref_model": None,  # Uses implicit reference model
                "tokenizer": tokenizer,
                "train_dataset": dataset,
                "args": dpo_config,
                "callbacks": rich_callbacks,
            }
            if val_dataset is not None:
                dpo_trainer_kwargs["eval_dataset"] = val_dataset
            trainer = DPOTrainer(**dpo_trainer_kwargs)

            # Remove PrinterCallback that HF Trainer adds when disable_tqdm=True
            try:
                from transformers.trainer_callback import PrinterCallback

                trainer.remove_callback(PrinterCallback)
            except (ImportError, ValueError):
                pass

            # Baseline evaluation (before training)
            # Prefer val_dataset; fall back to a subset of training data
            _dpo_eval_data = val_dataset
            if _dpo_eval_data is None:
                _dpo_eval_data = dataset.select(range(min(200, len(dataset))))

            baseline_metrics: dict[str, float] = {}
            if baseline:
                try:
                    _base_eval = trainer.evaluate(eval_dataset=_dpo_eval_data)
                    baseline_metrics = {
                        k: float(v) for k, v in _base_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass

            train_output = trainer.train()

            # Post-training evaluation (always run when val_dataset exists)
            trained_eval: dict[str, float] = {}
            if baseline or val_dataset is not None:
                try:
                    _trained_eval = trainer.evaluate(eval_dataset=_dpo_eval_data)
                    trained_eval = {
                        k: float(v) for k, v in _trained_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass

            model_save_path = str(output_dir / "final")
            trainer.save_model(model_save_path)
            tokenizer.save_pretrained(model_save_path)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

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

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                baseline_metrics=baseline_metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during DPO training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    f"  2. Increase gradient_accumulation_steps\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})\n"
                    "  4. Use a smaller model"
                ) from exc
            raise BackendError(f"DPO training failed: {exc}") from exc

    def merge_lora(self, model_path: str, output_path: str) -> str:
        """Merge LoRA adapters (delegates to TRL SFT merge logic)."""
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
        """Load the tokenizer."""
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
        """Estimate resource requirements for DPO training."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
            ref_model_factor=2.0,  # DPO keeps a reference model
            lora_enabled=config.lora.enabled,
        )
        return {
            "vram_mb": vram_mb,
            "disk_mb": vram_mb * 2,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("trl", TRLSFTBackend)
register_backend("trl-dpo", TRLDPOBackend)
