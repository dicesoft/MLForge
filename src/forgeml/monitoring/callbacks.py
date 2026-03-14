"""Training callbacks for monitoring."""

from __future__ import annotations

import logging
from typing import Any

from forgeml.monitoring.tensorboard import TensorBoardWriter

logger = logging.getLogger(__name__)


class TensorBoardCallback:
    """Training callback that logs metrics to TensorBoard.

    Implements the TrainingCallback protocol.
    """

    def __init__(self, log_dir: str) -> None:
        self._writer = TensorBoardWriter(log_dir)
        self._step = 0

    def on_train_begin(self, **kwargs: Any) -> None:
        """Called when training begins."""
        logger.info("TensorBoard logging to: %s", self._writer._log_dir)

    def on_step(self, step: int, loss: float, **kwargs: Any) -> None:
        """Log step-level metrics."""
        self._step = step
        self._writer.add_scalar("train/loss", loss, step)

        lr = kwargs.get("learning_rate")
        if lr is not None:
            self._writer.add_scalar("train/learning_rate", lr, step)

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], **kwargs: Any) -> None:
        """Log epoch-level metrics."""
        for key, value in metrics.items():
            self._writer.add_scalar(f"epoch/{key}", value, epoch)
        self._writer.flush()

    def on_log(self, metrics: dict[str, Any], **kwargs: Any) -> None:
        """Log arbitrary metrics."""
        step = metrics.pop("step", self._step)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self._writer.add_scalar(f"train/{key}", value, step)

    def on_save(self, path: str, **kwargs: Any) -> None:
        """Flush writer when a checkpoint is saved."""
        self._writer.flush()

    def close(self) -> None:
        """Close the TensorBoard writer."""
        self._writer.close()
