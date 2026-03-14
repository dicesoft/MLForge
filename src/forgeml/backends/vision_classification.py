"""Vision classification backend — HF Trainer + AutoModelForImageClassification + timm."""

from __future__ import annotations

import importlib.util
import logging
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import VisionBackend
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


@contextmanager
def _suppress_tqdm():
    """Temporarily disable tqdm progress bars to prevent TUI interference."""
    prev = os.environ.get("TQDM_DISABLE")
    os.environ["TQDM_DISABLE"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("TQDM_DISABLE", None)
        else:
            os.environ["TQDM_DISABLE"] = prev


class VisionClassificationBackend(VisionBackend):
    """HuggingFace Trainer-based image classification backend.

    Supports AutoModelForImageClassification models and timm models.
    Uses HF Trainer, so the existing Rich callbacks work out of the box.
    """

    extra_name = "vision"
    priority = 0

    @property
    def name(self) -> str:
        return "vision-classification"

    @property
    def supported_tasks(self) -> list[str]:
        return ["vision/classification"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and torchvision are available."""
        return all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("torch", "transformers", "torchvision", "accelerate")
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
        """Run image classification training.

        Args:
            config: Full ForgeML configuration.
            dataset: Vision dataset dict from VisionLoader (images, annotations, classes).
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

        try:
            from transformers import (
                AutoImageProcessor,
                AutoModelForImageClassification,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[vision]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            # Extract classes and label mapping
            classes = dataset.get("classes", [])
            if not classes:
                raise BackendError(
                    "No classes found in dataset. Image classification requires "
                    "labeled data (use ImageFolder format with class subdirectories)."
                )
            label2id = {label: idx for idx, label in enumerate(classes)}
            id2label = {idx: label for idx, label in enumerate(classes)}
            num_labels = len(classes)
            if config.model.num_labels and config.model.num_labels != num_labels:
                logger.warning(
                    "Config num_labels=%d does not match actual classes=%d. "
                    "Using actual class count (%d).",
                    config.model.num_labels,
                    num_labels,
                    num_labels,
                )

            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading image processor"):
                # Try timm first if available, fall back to HF auto
                image_processor = AutoImageProcessor.from_pretrained(
                    config.model.name,
                    trust_remote_code=config.model.trust_remote_code,
                )

            # Log processor input size and transforms
            proc_size = getattr(image_processor, "size", None)
            crop_size = getattr(image_processor, "crop_size", None)
            if proc_size and isinstance(proc_size, dict):
                h = proc_size.get("height", proc_size.get("shortest_edge", "?"))
                w = proc_size.get("width", proc_size.get("shortest_edge", "?"))
                input_dim = f"{h}x{w}"
            elif proc_size:
                input_dim = str(proc_size)
            elif crop_size and isinstance(crop_size, dict):
                input_dim = f"{crop_size.get('height', '?')}x{crop_size.get('width', '?')}"
            else:
                input_dim = "unknown"

            transforms = []
            if getattr(image_processor, "do_resize", False):
                transforms.append("resize")
            if getattr(image_processor, "do_center_crop", False):
                transforms.append("center_crop")
            if getattr(image_processor, "do_rescale", False):
                transforms.append("rescale")
            if getattr(image_processor, "do_normalize", False):
                transforms.append("normalize")

            from forgeml.cli._helpers import info as cli_info

            transform_str = ", ".join(transforms) if transforms else "none"
            cli_info(f"Model input: {input_dim} | Transforms: {transform_str}")

            with rich_model_loading("Loading classification model"):
                model = AutoModelForImageClassification.from_pretrained(
                    config.model.name,
                    num_labels=num_labels,
                    id2label=id2label,
                    label2id=label2id,
                    ignore_mismatched_sizes=True,
                    trust_remote_code=config.model.trust_remote_code,
                )

            # Freeze vision backbone if requested
            if config.model.freeze_vision:
                for param in model.base_model.parameters():
                    param.requires_grad = False
                logger.info("Frozen vision backbone — training classifier head only.")

            # Build HF Dataset from vision data
            hf_dataset = self._build_hf_dataset(dataset, image_processor, label2id)

            # Build eval dataset if val data is present
            eval_dataset = None
            if dataset.get("val_images") and dataset.get("val_annotations"):
                val_data = {
                    "images": dataset["val_images"],
                    "annotations": dataset["val_annotations"],
                    "classes": dataset.get("classes", []),
                }
                eval_dataset = self._build_hf_dataset(val_data, image_processor, label2id)
                logger.info("Eval dataset: %d samples", len(eval_dataset))

            # Build test dataset if test data is present
            test_dataset = None
            if dataset.get("test_images") and dataset.get("test_annotations"):
                test_data = {
                    "images": dataset["test_images"],
                    "annotations": dataset["test_annotations"],
                    "classes": dataset.get("classes", []),
                }
                test_dataset = self._build_hf_dataset(test_data, image_processor, label2id)
                logger.info("Test dataset: %d samples", len(test_dataset))

            # Training arguments
            use_fp16 = config.training.fp16 and device == "cuda"
            use_bf16 = config.training.bf16 and device == "cuda"

            steps_per_epoch = max(
                1,
                len(hf_dataset)
                // (config.training.batch_size * config.training.gradient_accumulation_steps),
            )
            total_steps = steps_per_epoch * config.training.epochs

            # Eval strategy: use config value, or default to "epoch" when eval data exists
            eval_strategy = "no"
            eval_steps_val = None
            if eval_dataset is not None:
                eval_strategy = config.training.eval_strategy or "epoch"
                eval_steps_val = config.training.eval_steps

            training_args_kwargs: dict[str, Any] = {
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
                "disable_tqdm": True,
                "remove_unused_columns": False,
                "eval_strategy": eval_strategy,
            }
            if eval_steps_val is not None:
                training_args_kwargs["eval_steps"] = eval_steps_val

            training_args = TrainingArguments(**training_args_kwargs)

            # Rich progress callbacks (HF Trainer compatible)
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

            trainer_kwargs: dict[str, Any] = {
                "model": model,
                "args": training_args,
                "train_dataset": hf_dataset,
                "callbacks": rich_callbacks,
            }
            if eval_dataset is not None:
                trainer_kwargs["eval_dataset"] = eval_dataset
                trainer_kwargs["compute_metrics"] = self._compute_metrics

            trainer = Trainer(**trainer_kwargs)

            # Remove PrinterCallback
            try:
                from transformers.trainer_callback import PrinterCallback

                trainer.remove_callback(PrinterCallback)
            except (ImportError, ValueError):
                pass

            # Baseline evaluation (before training)
            baseline_metrics: dict[str, float] = {}
            if baseline and eval_dataset is not None:
                try:
                    _base_eval = trainer.evaluate(eval_dataset=eval_dataset)
                    baseline_metrics = {
                        k: float(v) for k, v in _base_eval.items() if isinstance(v, (int, float))
                    }
                except Exception:
                    pass  # Skip baseline if evaluation fails

            train_output = trainer.train()

            with _suppress_tqdm():
                model_save_path = str(output_dir / "final")
                trainer.save_model(model_save_path)
                image_processor.save_pretrained(model_save_path)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time
            metrics = {
                "train_loss": train_output.training_loss,
                "train_steps": float(train_output.global_step),
            }

            # Post-training evaluation for baseline comparison
            if baseline and eval_dataset is not None:
                try:
                    _trained_eval = trainer.evaluate(eval_dataset=eval_dataset)
                    trained_eval = {
                        k: float(v) for k, v in _trained_eval.items() if isinstance(v, (int, float))
                    }
                    metrics.update(trained_eval)
                except Exception:
                    pass

            # Run test evaluation if test dataset provided
            if test_dataset is not None:
                logger.info("Running test evaluation...")
                test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
                for k, v in test_metrics.items():
                    if isinstance(v, (int, float)):
                        metrics[k] = float(v)

            for cb in callbacks:
                cb.on_epoch_end(epoch=config.training.epochs, metrics=metrics)

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
                baseline_metrics=baseline_metrics,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during classification training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Use a smaller model\n"
                    "  3. Reduce image resolution"
                ) from exc
            raise BackendError(f"Classification training failed: {exc}") from exc

    @staticmethod
    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        """Compute accuracy from Trainer eval predictions.

        Args:
            eval_pred: ``EvalPrediction`` from HF Trainer (logits, labels).

        Returns:
            Dict with "accuracy" metric.
        """
        import numpy as np

        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = float(np.mean(predictions == labels))
        return {"accuracy": accuracy}

    def _build_hf_dataset(
        self,
        vision_data: dict[str, Any],
        image_processor: Any,
        label2id: dict[str, int],
    ) -> Any:
        """Convert VisionLoader output to a HF Dataset for Trainer.

        Args:
            vision_data: Dict from VisionLoader with images, annotations, classes.
            image_processor: HF AutoImageProcessor instance.
            label2id: Mapping from class names to integer IDs.

        Returns:
            A HuggingFace Dataset compatible with Trainer.
        """
        import torch
        from PIL import Image
        from torch.utils.data import Dataset as TorchDataset

        images = vision_data["images"]
        labels = vision_data.get("annotations", {}).get("labels", [])

        class VisionClassificationDataset(TorchDataset):
            """Torch Dataset wrapping image paths and labels."""

            def __init__(
                self,
                image_paths: list[Any],
                label_list: list[str],
                processor: Any,
                label_map: dict[str, int],
            ) -> None:
                self.image_paths = image_paths
                self.labels = label_list
                self.processor = processor
                self.label_map = label_map

            def __len__(self) -> int:
                return len(self.image_paths)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                img = Image.open(self.image_paths[idx]).convert("RGB")
                encoding = self.processor(img, return_tensors="pt")
                # Flatten batch dimension from processor
                item = {k: v.squeeze(0) for k, v in encoding.items()}
                item["labels"] = torch.tensor(
                    self.label_map.get(self.labels[idx], 0),
                    dtype=torch.long,
                )
                return item

        return VisionClassificationDataset(images, labels, image_processor, label2id)

    def export_onnx(self, model_path: str, output_path: str) -> str:
        """Export classification model to ONNX format.

        Args:
            model_path: Path to the trained model directory.
            output_path: Path to save the ONNX model.

        Returns:
            Path to the exported ONNX file.
        """
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            model = AutoModelForImageClassification.from_pretrained(model_path)
            processor = AutoImageProcessor.from_pretrained(model_path)
            model.eval()

            # Create dummy input matching processor output
            dummy_input = torch.randn(1, 3, 224, 224)

            # Try to get actual size from processor
            size = getattr(processor, "size", None)
            if size and isinstance(size, dict):
                h = size.get("height", 224)
                w = size.get("width", 224)
                dummy_input = torch.randn(1, 3, h, w)

            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            if output_file.is_dir():
                output_file = output_file / "model.onnx"

            torch.onnx.export(
                model,
                dummy_input,
                str(output_file),
                input_names=["pixel_values"],
                output_names=["logits"],
                dynamic_axes={
                    "pixel_values": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                },
                opset_version=17,
            )

            return str(output_file)
        except Exception as exc:
            raise BackendError(f"ONNX export failed: {exc}") from exc

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for classification training."""
        base_vram_gb = 4.0
        batch_factor = config.training.batch_size / 32
        estimated_vram_mb = int(base_vram_gb * 1024 * max(1.0, batch_factor))
        return {
            "vram_mb": estimated_vram_mb,
            "disk_mb": 2048,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("vision-classification", VisionClassificationBackend)
