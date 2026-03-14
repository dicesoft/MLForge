"""TRL reinforcement learning backends — PPO, KTO, and ORPO training."""

from __future__ import annotations

import importlib.util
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


class TRLPPOBackend(LLMBackend):
    """TRL PPO backend — RLHF training with a reward model.

    PPO has a unique training loop: generate -> score -> optimize.
    Requires a reward model specified in config.model.reward_model.
    """

    extra_name = "trl"
    priority = 30

    @property
    def name(self) -> str:
        return "trl-ppo"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/rlhf"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and trl are available."""
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("torch", "transformers", "trl")
        )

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
        """Run PPO training with TRL.

        Args:
            config: Full ForgeML configuration.
            dataset: Pre-processed dataset with prompt/chosen/rejected columns.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

        Returns:
            TrainResult with model path and metrics.

        Raises:
            BackendError: On training failure or missing reward model.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        # Reject GGUF model repos early
        _check_gguf_model_name(config.model.name)

        if not config.model.reward_model:
            raise BackendError(
                "PPO/RLHF training requires a reward model. Set model.reward_model in your config."
            )

        try:
            from transformers import AutoTokenizer
            from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[trl]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            from forgeml.cli.console import console as cli_console

            with cli_console.status("[bold cyan]Loading model, tokenizer, and reward model..."):
                tokenizer = AutoTokenizer.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model = AutoModelForCausalLMWithValueHead.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )

                from transformers import pipeline

                reward_pipe = pipeline(
                    "text-classification",
                    model=config.model.reward_model,
                    device=device if device != "cpu" else -1,
                )

            ppo_config = PPOConfig(
                model_name=config.model.name,
                learning_rate=config.training.learning_rate,
                batch_size=config.training.batch_size,
                mini_batch_size=max(1, config.training.batch_size // 4),
                seed=config.training.seed,
                log_with="tensorboard" if config.monitoring.tensorboard else None,
                project_kwargs={
                    "logging_dir": config.monitoring.log_dir or str(output_dir / "logs"),
                },
            )

            trainer = PPOTrainer(
                config=ppo_config,
                model=model,
                tokenizer=tokenizer,
                dataset=dataset,
            )

            # PPO training loop: generate -> score -> optimize
            total_steps = config.training.max_train_steps or (
                len(dataset) // config.training.batch_size * config.training.epochs
            )
            all_rewards: list[float] = []

            for step in range(total_steps):
                # Sample a batch of prompts
                batch = dataset[step % len(dataset)]
                prompt_text = batch.get("prompt", "")
                if isinstance(prompt_text, str):
                    query_tensors = tokenizer(prompt_text, return_tensors="pt").input_ids[0]
                else:
                    query_tensors = tokenizer(prompt_text[0], return_tensors="pt").input_ids[0]

                # Generate response
                response_tensors = trainer.generate(
                    [query_tensors],
                    max_new_tokens=config.training.max_seq_length // 2,
                )
                response_text = tokenizer.decode(response_tensors[0], skip_special_tokens=True)

                # Score with reward model
                reward_output = reward_pipe(response_text, truncation=True)
                import torch

                reward = torch.tensor([reward_output[0]["score"]])
                all_rewards.append(reward.item())

                # PPO step
                trainer.step([query_tensors], [response_tensors[0]], [reward])

                if step % config.monitoring.log_steps == 0:
                    avg_reward = sum(all_rewards[-10:]) / max(1, len(all_rewards[-10:]))
                    logger.info("Step %d/%d — avg_reward: %.4f", step, total_steps, avg_reward)
                    for cb in callbacks:
                        cb.on_step(step=step, loss=avg_reward)

            model_save_path = str(output_dir / "final")
            trainer.save_pretrained(model_save_path)
            tokenizer.save_pretrained(model_save_path)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time
            avg_reward = sum(all_rewards) / max(1, len(all_rewards))
            metrics = {
                "avg_reward": avg_reward,
                "train_steps": float(total_steps),
            }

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
                    "Out of memory during PPO training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Use a smaller model or reward model\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})"
                ) from exc
            raise BackendError(f"PPO training failed: {exc}") from exc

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
        """Estimate resource requirements for PPO training."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
            ref_model_factor=3.0,  # PPO: model + ref model + reward model
            lora_enabled=config.lora.enabled,
        )
        return {
            "vram_mb": vram_mb,
            "disk_mb": vram_mb * 2,
            "estimated_time_minutes": 0,
        }


class TRLKTOBackend(LLMBackend):
    """TRL KTO backend — Kahneman-Tversky Optimization.

    Uses binary preference data (prompt, completion, label) where label
    indicates whether the completion is desirable (True) or not (False).
    """

    extra_name = "trl"
    priority = 40

    @property
    def name(self) -> str:
        return "trl-kto"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/kto"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and trl are available."""
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("torch", "transformers", "trl")
        )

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
        """Run KTO training with TRL.

        Args:
            config: Full ForgeML configuration.
            dataset: Dataset with prompt, completion, label columns.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

        Returns:
            TrainResult with model path and metrics.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        # Reject GGUF model repos early
        _check_gguf_model_name(config.model.name)

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from trl import KTOConfig, KTOTrainer
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[trl]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            from forgeml.cli.console import console as cli_console

            with cli_console.status("[bold cyan]Loading model and tokenizer..."):
                tokenizer = AutoTokenizer.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model_kwargs: dict[str, Any] = {
                    "trust_remote_code": config.model.trust_remote_code,
                }
                if config.model.quantization == "4bit" and device == "cuda":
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

                model = AutoModelForCausalLM.from_pretrained(config.model.name, **model_kwargs)

            kto_config = KTOConfig(
                output_dir=str(output_dir),
                num_train_epochs=config.training.epochs,
                per_device_train_batch_size=config.training.batch_size,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                warmup_steps=config.training.warmup_steps,
                lr_scheduler_type=config.training.lr_scheduler,
                logging_steps=config.monitoring.log_steps,
                logging_strategy="steps",
                save_steps=config.output.save_steps,
                seed=config.training.seed,
                report_to=["tensorboard"] if config.monitoring.tensorboard else [],
                logging_dir=config.monitoring.log_dir or str(output_dir / "logs"),
                beta=config.training.beta if config.training.beta is not None else 0.1,
                max_length=config.training.max_seq_length,
                disable_tqdm=True,
            )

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
            _hw_monitor = None
            if callbacks:
                from forgeml.monitoring.hardware import HardwareMonitorCallback

                _hw_monitor = next(
                    (cb for cb in callbacks if isinstance(cb, HardwareMonitorCallback)), None
                )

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

            from datasets.utils import disable_progress_bars

            disable_progress_bars()

            trainer = KTOTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=dataset,
                args=kto_config,
                callbacks=rich_callbacks,
            )

            try:
                from transformers.trainer_callback import PrinterCallback

                trainer.remove_callback(PrinterCallback)
            except (ImportError, ValueError):
                pass

            train_output = trainer.train()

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
                    "Out of memory during KTO training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Increase gradient_accumulation_steps\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})\n"
                    "  4. Use a smaller model"
                ) from exc
            raise BackendError(f"KTO training failed: {exc}") from exc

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
        """Estimate resource requirements for KTO training."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
            ref_model_factor=2.0,  # KTO keeps a reference model
            lora_enabled=config.lora.enabled,
        )
        return {
            "vram_mb": vram_mb,
            "disk_mb": vram_mb * 2,
            "estimated_time_minutes": 0,
        }


class TRLORPOBackend(LLMBackend):
    """TRL ORPO backend — Odds Ratio Preference Optimization.

    Uses the same data format as DPO (prompt/chosen/rejected pairs)
    but applies the ORPO loss function via TRL's ORPOTrainer.
    """

    extra_name = "trl"
    priority = 50

    @property
    def name(self) -> str:
        return "trl-orpo"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/orpo"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and trl are available."""
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("torch", "transformers", "trl")
        )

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
        """Run ORPO training with TRL.

        Args:
            config: Full ForgeML configuration.
            dataset: Dataset with prompt, chosen, rejected columns.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

        Returns:
            TrainResult with model path and metrics.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        # Reject GGUF model repos early
        _check_gguf_model_name(config.model.name)

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from trl import ORPOConfig, ORPOTrainer
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install forgeml[trl]"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            from forgeml.cli.console import console as cli_console

            with cli_console.status("[bold cyan]Loading model and tokenizer..."):
                tokenizer = AutoTokenizer.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model_kwargs: dict[str, Any] = {
                    "trust_remote_code": config.model.trust_remote_code,
                }
                if config.model.quantization == "4bit" and device == "cuda":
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

                model = AutoModelForCausalLM.from_pretrained(config.model.name, **model_kwargs)

            orpo_config = ORPOConfig(
                output_dir=str(output_dir),
                num_train_epochs=config.training.epochs,
                per_device_train_batch_size=config.training.batch_size,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                warmup_steps=config.training.warmup_steps,
                lr_scheduler_type=config.training.lr_scheduler,
                logging_steps=config.monitoring.log_steps,
                logging_strategy="steps",
                save_steps=config.output.save_steps,
                seed=config.training.seed,
                report_to=["tensorboard"] if config.monitoring.tensorboard else [],
                logging_dir=config.monitoring.log_dir or str(output_dir / "logs"),
                beta=config.training.beta if config.training.beta is not None else 0.1,
                max_length=config.training.max_seq_length,
                disable_tqdm=True,
            )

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
            _hw_monitor_orpo = None
            if callbacks:
                from forgeml.monitoring.hardware import HardwareMonitorCallback

                _hw_monitor_orpo = next(
                    (cb for cb in callbacks if isinstance(cb, HardwareMonitorCallback)), None
                )

            rich_callbacks = [
                RichProgressCallback(
                    total_steps=total_steps,
                    total_epochs=config.training.epochs,
                    log_file=log_file,
                    quiet=quiet,
                    run_id=run_id,
                    hw_monitor=_hw_monitor_orpo,
                ),
                RichTrainingSummaryCallback(run_id=run_id),
            ]

            from datasets.utils import disable_progress_bars

            disable_progress_bars()

            trainer = ORPOTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=dataset,
                args=orpo_config,
                callbacks=rich_callbacks,
            )

            try:
                from transformers.trainer_callback import PrinterCallback

                trainer.remove_callback(PrinterCallback)
            except (ImportError, ValueError):
                pass

            train_output = trainer.train()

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
                    "Out of memory during ORPO training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Increase gradient_accumulation_steps\n"
                    f"  3. Reduce max_seq_length (current: {config.training.max_seq_length})\n"
                    "  4. Use a smaller model"
                ) from exc
            raise BackendError(f"ORPO training failed: {exc}") from exc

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
        """Estimate resource requirements for ORPO training."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
            ref_model_factor=1.5,  # ORPO: slightly more than SFT
            lora_enabled=config.lora.enabled,
        )
        return {
            "vram_mb": vram_mb,
            "disk_mb": vram_mb * 2,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("trl-ppo", TRLPPOBackend)
register_backend("trl-kto", TRLKTOBackend)
register_backend("trl-orpo", TRLORPOBackend)
