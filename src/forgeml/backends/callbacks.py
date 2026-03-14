"""Training callback protocol and default implementation."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TrainingCallback(Protocol):
    """Protocol for training callbacks."""

    def on_train_begin(self, **kwargs: Any) -> None:
        """Called when training begins."""
        ...

    def on_step(self, step: int, loss: float, **kwargs: Any) -> None:
        """Called after each training step."""
        ...

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], **kwargs: Any) -> None:
        """Called at the end of each epoch."""
        ...

    def on_log(self, metrics: dict[str, Any], **kwargs: Any) -> None:
        """Called when metrics are logged."""
        ...

    def on_save(self, path: str, **kwargs: Any) -> None:
        """Called when a checkpoint is saved."""
        ...


class DefaultTrainingCallback:
    """Default no-op training callback implementation."""

    def on_train_begin(self, **kwargs: Any) -> None:
        """No-op."""

    def on_step(self, step: int, loss: float, **kwargs: Any) -> None:
        """No-op."""

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], **kwargs: Any) -> None:
        """No-op."""

    def on_log(self, metrics: dict[str, Any], **kwargs: Any) -> None:
        """No-op."""

    def on_save(self, path: str, **kwargs: Any) -> None:
        """No-op."""
