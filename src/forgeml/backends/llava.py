"""LLaVA multimodal VLM backend — HF Transformers + PEFT LoRA fine-tuning."""

from __future__ import annotations

import importlib.util
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import MultimodalBackend, _check_gguf_model_name
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


class LLaVABackend(MultimodalBackend):
    """HuggingFace LLaVA fine-tuning backend with LoRA via PEFT.

    Supports multimodal/vlm task. Uses LlavaForConditionalGeneration
    with AutoProcessor and SFTTrainer from TRL.
    """

    extra_name = "multimodal"
    priority = 0

    @property
    def name(self) -> str:
        return "llava"

    @property
    def supported_tasks(self) -> list[str]:
        return ["multimodal/vlm"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, peft, and Pillow are available."""
        return all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("torch", "transformers", "peft", "PIL")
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
    ) -> TrainResult:
        """Run LLaVA VLM fine-tuning.

        Args:
            config: Full ForgeML configuration.
            dataset: Multimodal dataset dict from MultimodalLoader.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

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
            import torch
            from peft import LoraConfig, get_peft_model
            from transformers import (
                AutoProcessor,
                LlavaForConditionalGeneration,
                TrainingArguments,
            )
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[multimodal]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            # Detect device
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"

            # Quantization config
            bnb_config = None
            if config.model.quantization == "4bit":
                if device != "cuda":
                    from forgeml.cli.console import warning

                    warning("4bit quantization requires CUDA. Falling back to full precision.")
                else:
                    try:
                        from transformers import BitsAndBytesConfig

                        bnb_config = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.float16,
                        )
                    except ImportError:
                        raise BackendError(
                            "4bit quantization requires bitsandbytes. "
                            "Install: pip install bitsandbytes"
                        )

            # Load processor and model
            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading LLaVA model"):
                processor = AutoProcessor.from_pretrained(config.model.name)
                model_kwargs: dict[str, Any] = {
                    "trust_remote_code": config.model.trust_remote_code,
                }
                if bnb_config:
                    model_kwargs["quantization_config"] = bnb_config
                model = LlavaForConditionalGeneration.from_pretrained(
                    config.model.name, **model_kwargs
                )

            # Freeze vision tower if configured
            freeze_vision = True
            if config.multimodal:
                freeze_vision = config.multimodal.freeze_vision_tower
            if freeze_vision and hasattr(model, "vision_tower"):
                for param in model.vision_tower.parameters():
                    param.requires_grad = False
                logger.info("Frozen vision tower.")

            # Apply LoRA if configured
            if config.lora.enabled:
                target_modules = config.lora.target_modules or [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                ]
                lora_config = LoraConfig(
                    r=config.lora.rank,
                    lora_alpha=config.lora.alpha,
                    lora_dropout=config.lora.dropout,
                    target_modules=target_modules,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lora_config)
                logger.info(
                    "LoRA applied: rank=%d, alpha=%d, targets=%s",
                    config.lora.rank,
                    config.lora.alpha,
                    target_modules,
                )

            # Build training dataset
            conversations = dataset.get("conversations", [])
            image_paths = dataset.get("image_paths", [])
            hf_dataset = self._build_hf_dataset(conversations, image_paths, processor)

            # Training arguments
            steps_per_epoch = max(
                1,
                len(hf_dataset)
                // (config.training.batch_size * config.training.gradient_accumulation_steps),
            )
            total_steps = steps_per_epoch * config.training.epochs

            training_args = TrainingArguments(
                output_dir=str(output_dir),
                num_train_epochs=config.training.epochs,
                per_device_train_batch_size=config.training.batch_size,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                warmup_steps=config.training.warmup_steps,
                lr_scheduler_type=config.training.lr_scheduler,
                fp16=(config.training.fp16 and device == "cuda"),
                bf16=(config.training.bf16 and device == "cuda"),
                logging_steps=config.monitoring.log_steps,
                save_steps=config.output.save_steps,
                save_total_limit=config.output.save_total_limit,
                seed=config.training.seed,
                report_to=["tensorboard"] if config.monitoring.tensorboard else [],
                logging_dir=config.monitoring.log_dir or str(output_dir / "logs"),
                use_cpu=(device == "cpu"),
                disable_tqdm=True,
                remove_unused_columns=False,
            )

            # Rich progress callbacks
            from forgeml.backends.rich_callback import (
                RichProgressCallback,
                RichTrainingSummaryCallback,
            )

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

            from transformers import Trainer

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=hf_dataset,
                callbacks=rich_callbacks,
            )

            # Remove PrinterCallback
            try:
                from transformers.trainer_callback import PrinterCallback

                trainer.remove_callback(PrinterCallback)
            except (ImportError, ValueError):
                pass

            # Baseline evaluation (before training)
            baseline_metrics: dict[str, float] = {}
            if baseline:
                try:
                    _base_eval = trainer.evaluate(eval_dataset=hf_dataset)
                    baseline_metrics = {
                        k: float(v) for k, v in _base_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass

            train_output = trainer.train()

            # Post-training evaluation
            trained_eval: dict[str, float] = {}
            if baseline:
                try:
                    _trained_eval = trainer.evaluate(eval_dataset=hf_dataset)
                    trained_eval = {
                        k: float(v) for k, v in _trained_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass

            # Save model
            model_save_path = str(output_dir / "final")
            trainer.save_model(model_save_path)
            processor.save_pretrained(model_save_path)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time
            metrics = {
                "train_loss": train_output.training_loss,
                "train_steps": float(train_output.global_step),
            }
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
                    "Out of memory during LLaVA training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Enable 4bit quantization\n"
                    "  3. Reduce image_size in multimodal config\n"
                    "  4. Use a smaller VLM model"
                ) from exc
            raise BackendError(f"LLaVA training failed: {exc}") from exc

    def _build_hf_dataset(
        self,
        conversations: list[dict[str, Any]],
        image_paths: list[str],
        processor: Any,
    ) -> Any:
        """Build a HF-compatible dataset from conversations and images."""
        from torch.utils.data import Dataset as TorchDataset

        class LLaVADataset(TorchDataset):
            """Torch dataset wrapping VLM conversations with images."""

            def __init__(
                self,
                convos: list[dict[str, Any]],
                imgs: list[str],
                proc: Any,
            ) -> None:
                self.conversations = convos
                self.image_paths = imgs
                self.processor = proc

            def __len__(self) -> int:
                return len(self.conversations)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                from PIL import Image

                sample = self.conversations[idx]
                img_path = self.image_paths[idx] if idx < len(self.image_paths) else ""

                # Load image
                image = None
                if img_path and not img_path.startswith("hf://"):
                    try:
                        image = Image.open(img_path).convert("RGB")
                    except Exception:
                        pass
                elif isinstance(sample.get("image"), Image.Image):
                    image = sample["image"].convert("RGB")

                # Build text from conversations
                convos = sample.get("conversations", [])
                text_parts = []
                for turn in convos:
                    role = turn.get("from", turn.get("role", ""))
                    value = turn.get("value", turn.get("content", ""))
                    if role in ("human", "user"):
                        text_parts.append(f"USER: {value}")
                    elif role in ("gpt", "assistant"):
                        text_parts.append(f"ASSISTANT: {value}")
                text = "\n".join(text_parts)

                # Process with processor
                if image is not None:
                    inputs = self.processor(
                        text=text,
                        images=image,
                        return_tensors="pt",
                        padding=True,
                    )
                else:
                    inputs = self.processor(
                        text=text,
                        return_tensors="pt",
                        padding=True,
                    )

                item = {k: v.squeeze(0) for k, v in inputs.items()}

                # Use input_ids as labels for causal LM training
                if "input_ids" in item:
                    item["labels"] = item["input_ids"].clone()

                return item

        return LLaVADataset(conversations, image_paths, processor)

    def infer(
        self,
        model_path: str,
        inputs: dict[str, Any],
    ) -> Any:
        """Run inference with mixed image+text inputs.

        Args:
            model_path: Path to the trained model.
            inputs: Dict with "image" (path) and "text" (prompt) keys.

        Returns:
            Generated text response.
        """
        try:
            from PIL import Image
            from transformers import AutoProcessor, LlavaForConditionalGeneration
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[multimodal]'"
            ) from exc

        processor = AutoProcessor.from_pretrained(model_path)
        model = LlavaForConditionalGeneration.from_pretrained(model_path)

        image = None
        if inputs.get("image"):
            image = Image.open(inputs["image"]).convert("RGB")

        text = inputs.get("text", "")
        prompt = f"USER: <image>\n{text}\nASSISTANT:"

        if image is not None:
            proc_inputs = processor(text=prompt, images=image, return_tensors="pt")
        else:
            proc_inputs = processor(text=prompt, return_tensors="pt")

        output = model.generate(**proc_inputs, max_new_tokens=200)
        result = processor.decode(output[0], skip_special_tokens=True)
        return result

    def export_gguf_vision(
        self,
        model_path: str,
        output_dir: str,
    ) -> tuple[str, str]:
        """Export VLM to GGUF format with separate mmproj.

        Args:
            model_path: Path to the trained model.
            output_dir: Output directory for GGUF files.

        Returns:
            Tuple of (model_gguf_path, mmproj_gguf_path).
        """
        from forgeml.llamacpp.manager import LlamaCppManager

        manager = LlamaCppManager()
        if not manager.is_installed():
            raise BackendError("llama.cpp binaries not installed. Required for GGUF vision export.")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        model_gguf = str(output_path / "model.gguf")
        mmproj_gguf = str(output_path / "mmproj.gguf")

        convert_script = manager.bin_dir / "convert_hf_to_gguf.py"
        if not convert_script.exists():
            convert_script = manager.bin_dir.parent / "convert_hf_to_gguf.py"

        import subprocess
        import sys

        # Convert main LLM model
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(convert_script),
                    model_path,
                    "--outfile",
                    model_gguf,
                    "--outtype",
                    "f16",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise BackendError(f"GGUF conversion failed: {exc.stderr}") from exc

        # Convert mmproj (vision projector)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(convert_script),
                    model_path,
                    "--outfile",
                    mmproj_gguf,
                    "--outtype",
                    "f16",
                    "--mmproj",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise BackendError(f"GGUF mmproj conversion failed: {exc.stderr}") from exc

        return model_gguf, mmproj_gguf

    def merge_lora(self, model_path: str, output_path: str) -> str:
        """Merge LoRA adapters into the base model.

        Args:
            model_path: Path to the LoRA adapter checkpoint.
            output_path: Path to save the merged model.

        Returns:
            Path to the merged model directory.
        """
        try:
            from peft import PeftModel
            from transformers import AutoProcessor, LlavaForConditionalGeneration
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[multimodal]'"
            ) from exc

        model = LlavaForConditionalGeneration.from_pretrained(model_path)
        model = PeftModel.from_pretrained(model, model_path)
        merged = model.merge_and_unload()

        out = Path(output_path)
        out.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(out))

        processor = AutoProcessor.from_pretrained(model_path)
        processor.save_pretrained(str(out))

        return str(out)

    def get_tokenizer(self, config: ForgeConfig) -> Any:
        """Load and return the tokenizer/processor for the configured model."""
        try:
            from transformers import AutoProcessor
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install transformers"
            ) from exc
        return AutoProcessor.from_pretrained(config.model.name)

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for LLaVA training."""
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
            "disk_mb": 10240,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("llava", LLaVABackend)
