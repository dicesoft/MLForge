"""Base evaluator abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod

from rich.table import Table

from forgeml.evaluation.results import EvalResult


class BaseEvaluator(ABC):
    """Abstract base class for all evaluators.

    Subclasses must implement ``name`` and ``evaluate()``.
    The ``format_results()`` method provides a default Rich table
    representation that can be overridden for custom formatting.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the evaluator name (e.g. 'lm-eval', 'gguf-perplexity')."""

    @abstractmethod
    def evaluate(self, model_path: str, **kwargs: object) -> EvalResult:
        """Run evaluation on a model.

        Args:
            model_path: Path to the model to evaluate.
            **kwargs: Evaluator-specific options.

        Returns:
            EvalResult containing metrics and metadata.
        """

    def format_results(self, result: EvalResult) -> Table:
        """Format an EvalResult as a Rich table.

        Args:
            result: The evaluation result to format.

        Returns:
            A Rich Table ready to print.
        """
        table = Table(
            title=f"Evaluation Results — {result.task_name}",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        for metric_name, value in sorted(result.metrics.items()):
            if isinstance(value, float):
                table.add_row(metric_name, f"{value:.4f}")
            else:
                table.add_row(metric_name, str(value))

        table.add_section()
        table.add_row("Model", result.model_path)
        table.add_row("Duration", f"{result.duration_seconds:.1f}s")

        return table
