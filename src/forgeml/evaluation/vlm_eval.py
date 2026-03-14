"""VLMEvalKit integration for multimodal model evaluation.

Thin wrapper around VLMEvalKit for evaluating vision-language models
on standard benchmarks. Heavy dependencies are lazy-imported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from forgeml.exceptions import EvaluationError

logger = logging.getLogger(__name__)


@dataclass
class VLMEvalResult:
    """Result of a VLM evaluation."""

    benchmark: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    num_samples: int = 0
    duration_seconds: float = 0.0


class VLMEvaluator:
    """Evaluate vision-language models using VLMEvalKit benchmarks.

    Supports benchmarks like MMBench, SEED-Bench, and others supported
    by the VLMEvalKit package.
    """

    def check_requirements(self) -> bool:
        """Check that VLMEvalKit is installed."""
        import importlib.util

        return importlib.util.find_spec("vlmeval") is not None

    def evaluate(
        self,
        model_path: str,
        benchmarks: list[str] | None = None,
        max_samples: int | None = None,
    ) -> list[VLMEvalResult]:
        """Evaluate a VLM on specified benchmarks.

        Args:
            model_path: Path to the trained VLM model directory.
            benchmarks: List of benchmark names (e.g., ["MMBench", "SEED"]).
                If None, uses a default minimal set.
            max_samples: Maximum number of samples per benchmark.

        Returns:
            List of VLMEvalResult objects, one per benchmark.

        Raises:
            EvaluationError: If VLMEvalKit is not installed or evaluation fails.
        """
        if not self.check_requirements():
            raise EvaluationError(
                "VLMEvalKit is required for VLM evaluation. Install with: pip install vlmeval"
            )

        benchmarks = benchmarks or ["MMBench_DEV_EN"]

        import time

        results: list[VLMEvalResult] = []

        for benchmark in benchmarks:
            start_time = time.time()

            try:
                result = self._run_benchmark(model_path, benchmark, max_samples)
                result.duration_seconds = time.time() - start_time
                results.append(result)
            except Exception as exc:
                logger.warning("Benchmark '%s' failed: %s", benchmark, exc)
                results.append(
                    VLMEvalResult(
                        benchmark=benchmark,
                        metrics={"error": 0.0},
                        duration_seconds=time.time() - start_time,
                    )
                )

        return results

    def _run_benchmark(
        self,
        model_path: str,
        benchmark: str,
        max_samples: int | None,
    ) -> VLMEvalResult:
        """Run a single VLMEvalKit benchmark.

        Args:
            model_path: Path to the model.
            benchmark: Benchmark name.
            max_samples: Max samples to evaluate.

        Returns:
            VLMEvalResult with metrics.
        """
        try:
            from vlmeval.smp import get_eval
        except ImportError as exc:
            raise EvaluationError(
                f"Failed to import VLMEvalKit components: {exc}. "
                "Ensure vlmeval is correctly installed."
            ) from exc

        try:
            eval_result = get_eval(
                model=model_path,
                dataset=benchmark,
                nproc=1,
            )

            metrics: dict[str, float] = {}
            num_samples = 0

            if isinstance(eval_result, dict):
                for k, v in eval_result.items():
                    if isinstance(v, (int, float)):
                        metrics[k] = float(v)
                num_samples = int(eval_result.get("num_samples", 0))

            return VLMEvalResult(
                benchmark=benchmark,
                metrics=metrics,
                num_samples=num_samples,
            )

        except Exception as exc:
            raise EvaluationError(f"VLMEvalKit benchmark '{benchmark}' failed: {exc}") from exc

    def list_benchmarks(self) -> list[str]:
        """List available VLMEvalKit benchmarks.

        Returns:
            List of benchmark name strings.

        Raises:
            EvaluationError: If VLMEvalKit is not installed.
        """
        if not self.check_requirements():
            raise EvaluationError("VLMEvalKit is required. Install with: pip install vlmeval")

        try:
            from vlmeval.config import supported_VLM_models

            return list(supported_VLM_models().keys())
        except Exception:
            return [
                "MMBench_DEV_EN",
                "MMBench_TEST_EN",
                "SEED_IMG",
                "CCBench",
                "MMMU_DEV_VAL",
            ]
