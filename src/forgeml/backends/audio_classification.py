"""Audio classification backend — HF Trainer + AutoModelForAudioClassification."""

from __future__ import annotations

import importlib.util
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import AudioBackend
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


class AudioClassificationBackend(AudioBackend):
    """HuggingFace Trainer-based audio classification backend.

    Uses AutoModelForAudioClassification with HF Trainer for audio
    classification fine-tuning.
    """

    extra_name = "audio"
    priority = 10

    @property
    def name(self) -> str:
        return "audio-classification"

    @property
    def supported_tasks(self) -> list[str]:
        return ["audio/classification"]

    def check_requirements(self) -> bool:
        """Check that torch, transformers, and librosa are available."""
        return all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("torch", "transformers", "librosa")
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
        """Run audio classification training.

        Args:
            config: Full ForgeML configuration.
            dataset: Audio dataset dict from AudioLoader (audio arrays, labels).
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
            import torch
            from transformers import (
                AutoFeatureExtractor,
                AutoModelForAudioClassification,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[audio]'"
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

            # Extract labels and build label mapping
            labels_list = dataset.get("labels", [])
            unique_labels = sorted(set(labels_list))
            if not unique_labels:
                raise BackendError(
                    "No labels found in audio dataset. Audio classification "
                    "requires labeled data (use subdirectories as class names)."
                )

            label2id = {label: idx for idx, label in enumerate(unique_labels)}
            id2label = {idx: label for idx, label in enumerate(unique_labels)}
            num_labels = len(unique_labels)

            # Load feature extractor and model
            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading audio classification model"):
                feature_extractor = AutoFeatureExtractor.from_pretrained(config.model.name)
                model = AutoModelForAudioClassification.from_pretrained(
                    config.model.name,
                    num_labels=num_labels,
                    id2label=id2label,
                    label2id=label2id,
                    ignore_mismatched_sizes=True,
                )

            # Build training dataset
            audio_arrays = dataset.get("audio", [])
            sample_rate = (
                dataset.get("sample_rates", [16000])[0] if dataset.get("sample_rates") else 16000
            )

            hf_dataset = self._build_hf_dataset(
                audio_arrays, labels_list, feature_extractor, label2id, sample_rate
            )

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

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=hf_dataset,
                callbacks=rich_callbacks,
                compute_metrics=self._compute_metrics,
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
            feature_extractor.save_pretrained(model_save_path)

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
                    "Out of memory during audio classification training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Use a smaller model\n"
                    "  3. Reduce max_duration in audio config"
                ) from exc
            raise BackendError(f"Audio classification training failed: {exc}") from exc

    @staticmethod
    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        """Compute accuracy from Trainer eval predictions."""
        import numpy as np

        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = float(np.mean(predictions == labels))
        return {"accuracy": accuracy}

    def _build_hf_dataset(
        self,
        audio_arrays: list[Any],
        labels: list[str],
        feature_extractor: Any,
        label2id: dict[str, int],
        sample_rate: int,
    ) -> Any:
        """Build a HF-compatible dataset from audio arrays and labels."""
        import torch
        from torch.utils.data import Dataset as TorchDataset

        class AudioClassificationDataset(TorchDataset):
            """Torch dataset wrapping audio arrays for classification."""

            def __init__(
                self,
                audios: list[Any],
                label_list: list[str],
                extractor: Any,
                label_map: dict[str, int],
                sr: int,
            ) -> None:
                self.audios = audios
                self.labels = label_list
                self.extractor = extractor
                self.label_map = label_map
                self.sample_rate = sr

            def __len__(self) -> int:
                return len(self.audios)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                audio = self.audios[idx]

                inputs = self.extractor(
                    audio,
                    sampling_rate=self.sample_rate,
                    return_tensors="pt",
                    padding=True,
                )
                item = {k: v.squeeze(0) for k, v in inputs.items()}

                label_str = self.labels[idx] if idx < len(self.labels) else ""
                item["labels"] = torch.tensor(self.label_map.get(label_str, 0), dtype=torch.long)
                return item

        return AudioClassificationDataset(
            audio_arrays, labels, feature_extractor, label2id, sample_rate
        )

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for audio classification training."""
        base_vram_gb = 2.0
        batch_factor = config.training.batch_size / 16
        estimated_vram_mb = int(base_vram_gb * 1024 * max(1.0, batch_factor))
        return {
            "vram_mb": estimated_vram_mb,
            "disk_mb": 1024,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("audio-classification", AudioClassificationBackend)
