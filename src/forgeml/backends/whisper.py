"""Whisper ASR backend — HF Transformers Whisper fine-tuning via Seq2SeqTrainer."""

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


class WhisperBackend(AudioBackend):
    """HuggingFace Transformers Whisper fine-tuning backend.

    Uses WhisperProcessor and WhisperForConditionalGeneration with
    Seq2SeqTrainer for ASR fine-tuning.
    """

    extra_name = "audio"
    priority = 0

    @property
    def name(self) -> str:
        return "whisper"

    @property
    def supported_tasks(self) -> list[str]:
        return ["audio/asr"]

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
        """Run Whisper ASR fine-tuning.

        Args:
            config: Full ForgeML configuration.
            dataset: Audio dataset dict from AudioLoader.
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
                Seq2SeqTrainer,
                Seq2SeqTrainingArguments,
                WhisperForConditionalGeneration,
                WhisperProcessor,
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

            # Load processor and model
            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading Whisper model"):
                processor = WhisperProcessor.from_pretrained(config.model.name)
                model = WhisperForConditionalGeneration.from_pretrained(config.model.name)

            # Set language if provided in audio config
            language = None
            if config.audio and config.audio.language:
                language = config.audio.language
                model.generation_config.language = language
                model.generation_config.task = "transcribe"

            # Prepare training dataset
            audio_arrays = dataset.get("audio", [])
            transcriptions = dataset.get("transcriptions", [])
            sample_rate = (
                dataset.get("sample_rates", [16000])[0] if dataset.get("sample_rates") else 16000
            )

            # Build HF dataset from audio arrays
            hf_dataset = self._build_hf_dataset(
                audio_arrays, transcriptions, processor, sample_rate
            )

            # Training arguments
            training_args = Seq2SeqTrainingArguments(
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
                predict_with_generate=True,
                generation_max_length=225,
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

            steps_per_epoch = max(
                1,
                len(hf_dataset)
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

            trainer = Seq2SeqTrainer(
                model=model,
                args=training_args,
                train_dataset=hf_dataset,
                callbacks=rich_callbacks,
                processing_class=processor.feature_extractor,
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
                    "Out of memory during Whisper training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Use a smaller Whisper model (e.g., whisper-small)\n"
                    "  3. Reduce max_duration in audio config"
                ) from exc
            raise BackendError(f"Whisper training failed: {exc}") from exc

    def _build_hf_dataset(
        self,
        audio_arrays: list[Any],
        transcriptions: list[str],
        processor: Any,
        sample_rate: int,
    ) -> Any:
        """Build a HF-compatible dataset from audio arrays and transcriptions."""
        from torch.utils.data import Dataset as TorchDataset

        class WhisperDataset(TorchDataset):
            """Torch dataset wrapping audio arrays for Whisper training."""

            def __init__(
                self,
                audios: list[Any],
                texts: list[str],
                proc: Any,
                sr: int,
            ) -> None:
                self.audios = audios
                self.texts = texts
                self.processor = proc
                self.sample_rate = sr

            def __len__(self) -> int:
                return len(self.audios)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                audio = self.audios[idx]
                text = self.texts[idx] if idx < len(self.texts) else ""

                input_features = self.processor(
                    audio,
                    sampling_rate=self.sample_rate,
                    return_tensors="pt",
                ).input_features.squeeze(0)

                labels = self.processor.tokenizer(text, return_tensors="pt").input_ids.squeeze(0)

                return {
                    "input_features": input_features,
                    "labels": labels,
                }

        return WhisperDataset(audio_arrays, transcriptions, processor, sample_rate)

    def transcribe(self, model_path: str, audio_path: str) -> str:
        """Transcribe audio to text using the trained Whisper model.

        Args:
            model_path: Path to the trained model directory.
            audio_path: Path to the audio file.

        Returns:
            Transcribed text string.
        """
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install transformers"
            ) from exc

        pipe = pipeline(
            "automatic-speech-recognition",
            model=model_path,
            device="cpu",
        )
        result = pipe(audio_path)
        return result["text"]

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for Whisper training."""
        # Base VRAM for Whisper-small ~2GB, scale with batch size
        base_vram_gb = 4.0
        batch_factor = config.training.batch_size / 8
        estimated_vram_mb = int(base_vram_gb * 1024 * max(1.0, batch_factor))
        return {
            "vram_mb": estimated_vram_mb,
            "disk_mb": 3072,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("whisper", WhisperBackend)
