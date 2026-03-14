"""Sentence Transformers backend — embedding and retrieval training."""

from __future__ import annotations

import importlib.util
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import BaseBackend
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)

# Supported loss functions for embedding training
_SUPPORTED_LOSSES = {
    "mnrl": "MultipleNegativesRankingLoss",
    "triplet": "TripletLoss",
    "cosent": "CoSENTLoss",
    "cosine": "CosineSimilarityLoss",
    "matryoshka": "MatryoshkaLoss",
}


class SentenceTransformersBackend(BaseBackend):
    """Sentence Transformers backend for embedding and retrieval training.

    Unlike LLM backends, this extends BaseBackend directly since
    embeddings are not LLMs and don't need merge_lora/get_tokenizer.

    Supports MNRL, triplet, CoSENT, cosine similarity, and Matryoshka losses.
    """

    extra_name = "embeddings"
    priority = 60

    @property
    def name(self) -> str:
        return "sentence-transformers"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/embedding", "text/retrieval"]

    def check_requirements(self) -> bool:
        """Check that sentence-transformers and torch are available."""
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("torch", "sentence_transformers")
        )

    def _get_loss(self, config: ForgeConfig, model: Any) -> Any:
        """Get the loss function based on config and dataset format.

        Args:
            config: Full ForgeML configuration.
            model: Sentence Transformers model instance.

        Returns:
            A loss function instance.
        """
        from sentence_transformers import losses

        method = config.training.method
        fmt = config.dataset.format or "triplet"

        if method != "auto" and method in _SUPPORTED_LOSSES:
            loss_cls_name = _SUPPORTED_LOSSES[method]
        elif fmt == "triplet":
            loss_cls_name = "MultipleNegativesRankingLoss"
        elif fmt == "scored_pair":
            loss_cls_name = "CosineSimilarityLoss"
        else:
            loss_cls_name = "MultipleNegativesRankingLoss"

        loss_cls = getattr(losses, loss_cls_name, None)
        if loss_cls is None:
            raise BackendError(
                f"Loss function '{loss_cls_name}' not found in sentence_transformers.losses. "
                f"Available methods: {', '.join(sorted(_SUPPORTED_LOSSES.keys()))}"
            )

        return loss_cls(model=model)

    def _prepare_examples(self, dataset: Any, config: ForgeConfig) -> list[Any]:
        """Convert dataset to InputExample format for sentence-transformers.

        Args:
            dataset: HuggingFace dataset.
            config: Full ForgeML configuration.

        Returns:
            List of InputExample instances.
        """
        from sentence_transformers import InputExample

        fmt = config.dataset.format or "triplet"
        examples = []

        for row in dataset:
            if fmt == "triplet":
                examples.append(
                    InputExample(
                        texts=[
                            row.get("anchor", ""),
                            row.get("positive", ""),
                            row.get("negative", ""),
                        ]
                    )
                )
            elif fmt == "scored_pair":
                examples.append(
                    InputExample(
                        texts=[
                            row.get("sentence1", ""),
                            row.get("sentence2", ""),
                        ],
                        label=float(row.get("score", 0.0)),
                    )
                )

        return examples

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
        """Run embedding/retrieval training with sentence-transformers.

        Args:
            config: Full ForgeML configuration.
            dataset: Pre-processed dataset.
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

        try:
            from sentence_transformers import SentenceTransformer
            from torch.utils.data import DataLoader
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[embeddings]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading sentence transformer model"):
                model = SentenceTransformer(config.model.name)

            loss = self._get_loss(config, model)
            examples = self._prepare_examples(dataset, config)

            train_dataloader = DataLoader(
                examples,
                shuffle=True,
                batch_size=config.training.batch_size,
            )

            warmup_steps = config.training.warmup_steps
            total_steps = len(train_dataloader) * config.training.epochs

            logger.info(
                "Training embedding model: %d examples, %d epochs, %d steps",
                len(examples),
                config.training.epochs,
                total_steps,
            )

            model.fit(
                train_objectives=[(train_dataloader, loss)],
                epochs=config.training.epochs,
                warmup_steps=warmup_steps,
                output_path=str(output_dir / "final"),
                show_progress_bar=not quiet,
            )

            model_save_path = str(output_dir / "final")

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time
            metrics = {
                "train_steps": float(total_steps),
                "num_examples": float(len(examples)),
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
                    "Out of memory during embedding training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Use a smaller model"
                ) from exc
            raise BackendError(f"Embedding training failed: {exc}") from exc

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for embedding training."""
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
            "disk_mb": 2048,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("sentence-transformers", SentenceTransformersBackend)
