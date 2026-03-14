"""GGUF perplexity evaluator — uses llama.cpp llama-perplexity binary."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from rich.table import Table

from forgeml.evaluation.base import BaseEvaluator
from forgeml.evaluation.results import EvalResult
from forgeml.exceptions import EvaluationError


def _get_perplexity_binary() -> Path:
    """Locate the llama-perplexity binary via LlamaCppManager.

    Returns:
        Path to the llama-perplexity binary.

    Raises:
        EvaluationError: If the binary cannot be found.
    """
    from forgeml.llamacpp.manager import LlamaCppManager

    manager = LlamaCppManager()
    if not manager.is_installed():
        raise EvaluationError(
            "llama.cpp binaries are not installed.\n"
            "Install them with: forge convert gguf --install-llamacpp\n"
            "The llama-perplexity binary is required for GGUF evaluation."
        )

    suffix = ".exe" if manager.platform == "windows" else ""
    binary = manager.bin_dir / f"llama-perplexity{suffix}"
    if not binary.exists():
        raise EvaluationError(
            f"llama-perplexity binary not found at {binary}.\n"
            "It may not be included in your llama.cpp release.\n"
            "Try updating llama.cpp or building from source."
        )
    return binary


def _get_bench_binary() -> Path:
    """Locate the llama-bench binary via LlamaCppManager.

    Returns:
        Path to the llama-bench binary.

    Raises:
        EvaluationError: If the binary cannot be found.
    """
    from forgeml.llamacpp.manager import LlamaCppManager

    manager = LlamaCppManager()
    if not manager.is_installed():
        raise EvaluationError(
            "llama.cpp binaries are not installed.\n"
            "Install them with: forge convert gguf --install-llamacpp"
        )

    suffix = ".exe" if manager.platform == "windows" else ""
    binary = manager.bin_dir / f"llama-bench{suffix}"
    if not binary.exists():
        raise EvaluationError(
            f"llama-bench binary not found at {binary}.\n"
            "It may not be included in your llama.cpp release.\n"
            "Try updating llama.cpp or building from source."
        )
    return binary


def _parse_perplexity_output(stdout: str) -> dict[str, float]:
    """Parse perplexity metrics from llama-perplexity stdout.

    The binary outputs lines like:
        Final estimate: PPL = 5.1234 +/- 0.0567
        perplexity: 5.1234 [512 tokens, ...]

    Args:
        stdout: Raw stdout from llama-perplexity.

    Returns:
        Dict of extracted metrics.
    """
    metrics: dict[str, float] = {}

    # Match "Final estimate: PPL = <value>"
    final_match = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", stdout)
    if final_match:
        metrics["perplexity"] = float(final_match.group(1))
        metrics["perplexity_stderr"] = float(final_match.group(2))
        return metrics

    # Fallback: match "perplexity: <value>"
    ppl_match = re.search(r"perplexity:\s*([\d.]+)", stdout)
    if ppl_match:
        metrics["perplexity"] = float(ppl_match.group(1))

    # Try to extract tokens/sec
    tps_match = re.search(r"([\d.]+)\s*tokens/s", stdout)
    if tps_match:
        metrics["tokens_per_second"] = float(tps_match.group(1))

    if not metrics:
        raise EvaluationError(
            "Could not parse perplexity from llama-perplexity output.\n"
            f"Raw output:\n{stdout[:1000]}"
        )

    return metrics


class GGUFPerplexityEvaluator(BaseEvaluator):
    """Evaluator that measures perplexity of GGUF models.

    Uses the ``llama-perplexity`` binary from llama.cpp to compute
    perplexity on a text dataset. The binary is located via
    ``LlamaCppManager``.
    """

    @property
    def name(self) -> str:
        return "gguf-perplexity"

    def evaluate(
        self,
        model_path: str,
        *,
        dataset_path: str | None = None,
        context_size: int = 512,
        **kwargs: Any,
    ) -> EvalResult:
        """Run perplexity evaluation on a GGUF model.

        Args:
            model_path: Path to the GGUF model file.
            dataset_path: Path to a text file for perplexity evaluation.
                If not provided, uses wikitext-2 test set (downloaded by the binary).
            context_size: Context window size for evaluation.
            **kwargs: Additional arguments (unused).

        Returns:
            EvalResult with perplexity metrics.

        Raises:
            EvaluationError: If the binary is not found or evaluation fails.
        """
        from forgeml.utils.subprocess import safe_run

        model = Path(model_path).resolve()
        if not model.exists():
            raise EvaluationError(f"GGUF model not found: {model}")

        binary = _get_perplexity_binary()

        cmd: list[str] = [
            str(binary),
            "--model",
            str(model),
            "--ctx-size",
            str(context_size),
        ]

        if dataset_path:
            ds = Path(dataset_path).resolve()
            if not ds.exists():
                raise EvaluationError(f"Dataset file not found: {ds}")
            cmd.extend(["--file", str(ds)])

        start = time.time()
        try:
            result = safe_run(cmd, timeout=3600)
        except Exception as exc:
            raise EvaluationError(f"llama-perplexity failed: {exc}") from exc
        duration = time.time() - start

        stdout = result.stdout or ""
        metrics = _parse_perplexity_output(stdout)

        return EvalResult(
            task_name="gguf-perplexity",
            metrics=metrics,
            model_path=model_path,
            duration_seconds=duration,
        )


def _get_file_size_mb(path: str | Path) -> float:
    """Get file size in MB."""
    return Path(path).stat().st_size / (1024 * 1024)


def compare_models(
    model_paths: list[str],
    *,
    dataset_path: str | None = None,
    context_size: int = 512,
) -> Table:
    """Run perplexity evaluation across multiple GGUF files and produce a comparison table.

    This is a showcase feature for comparing different quantizations of the same model.
    The table includes model name, file size, perplexity, and tokens/sec.

    Args:
        model_paths: List of paths to GGUF model files.
        dataset_path: Optional path to text dataset for evaluation.
        context_size: Context window size for evaluation.

    Returns:
        Rich Table with side-by-side comparison of all models.

    Raises:
        EvaluationError: If no models are provided or evaluation fails.
    """
    if not model_paths:
        raise EvaluationError("No model paths provided for comparison.")

    if len(model_paths) < 2:
        raise EvaluationError("At least 2 models are required for comparison.")

    evaluator = GGUFPerplexityEvaluator()
    results: list[tuple[str, float, EvalResult]] = []

    for path in model_paths:
        model_file = Path(path).resolve()
        if not model_file.exists():
            raise EvaluationError(f"GGUF model not found: {model_file}")

        size_mb = _get_file_size_mb(model_file)
        result = evaluator.evaluate(
            str(model_file),
            dataset_path=dataset_path,
            context_size=context_size,
        )
        results.append((str(model_file), size_mb, result))

    # Build the comparison table
    table = Table(
        title="GGUF Model Comparison",
        show_header=True,
        header_style="bold cyan",
        title_style="bold white",
        show_lines=True,
        padding=(0, 1),
    )
    table.add_column("Model", style="bold", max_width=40, no_wrap=True)
    table.add_column("Size", justify="right", style="dim")
    table.add_column("Perplexity", justify="right")
    table.add_column("PPL StdErr", justify="right", style="dim")
    table.add_column("Tokens/s", justify="right")
    table.add_column("Duration", justify="right", style="dim")

    # Find best (lowest) perplexity for highlighting
    ppl_values = [r.metrics.get("perplexity", float("inf")) for _, _, r in results]
    best_ppl = min(ppl_values) if ppl_values else float("inf")

    for model_path, size_mb, result in results:
        model_name = Path(model_path).name
        ppl = result.metrics.get("perplexity")
        ppl_err = result.metrics.get("perplexity_stderr")
        tps = result.metrics.get("tokens_per_second")

        # Format size
        if size_mb >= 1024:
            size_str = f"{size_mb / 1024:.2f} GB"
        else:
            size_str = f"{size_mb:.1f} MB"

        # Format perplexity with highlight for best
        if ppl is not None:
            if abs(ppl - best_ppl) < 0.001:
                ppl_str = f"[bold green]{ppl:.4f}[/bold green]"
            else:
                ppl_str = f"{ppl:.4f}"
        else:
            ppl_str = "N/A"

        ppl_err_str = f"{ppl_err:.4f}" if ppl_err is not None else "-"
        tps_str = f"{tps:.1f}" if tps is not None else "-"
        dur_str = f"{result.duration_seconds:.1f}s"

        table.add_row(model_name, size_str, ppl_str, ppl_err_str, tps_str, dur_str)

    return table


def run_benchmark(model_path: str) -> str:
    """Run llama-bench on a GGUF model and return the raw output.

    Args:
        model_path: Path to the GGUF model file.

    Returns:
        Raw stdout from llama-bench.

    Raises:
        EvaluationError: If the binary is not found or benchmark fails.
    """
    from forgeml.utils.subprocess import safe_run

    model = Path(model_path).resolve()
    if not model.exists():
        raise EvaluationError(f"GGUF model not found: {model}")

    binary = _get_bench_binary()

    cmd: list[str] = [
        str(binary),
        "--model",
        str(model),
    ]

    try:
        result = safe_run(cmd, timeout=1800)
    except Exception as exc:
        raise EvaluationError(f"llama-bench failed: {exc}") from exc

    return result.stdout or ""
