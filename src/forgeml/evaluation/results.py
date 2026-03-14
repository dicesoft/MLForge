"""Evaluation result dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class EvalResult:
    """Result of an evaluation run.

    Attributes:
        task_name: Name of the evaluation task or benchmark suite.
        metrics: Dictionary of metric name to value.
        model_path: Path to the model that was evaluated.
        timestamp: ISO-format timestamp of when the evaluation was run.
        duration_seconds: Wall-clock time for the evaluation in seconds.
    """

    task_name: str
    metrics: dict[str, float] = field(default_factory=dict)
    model_path: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict of all fields."""
        return {
            "task_name": self.task_name,
            "metrics": self.metrics,
            "model_path": self.model_path,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
        }
