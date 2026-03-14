"""lm-eval-harness evaluator — wraps EleutherAI/lm-evaluation-harness."""

from __future__ import annotations

import importlib.util
import logging
import time
from pathlib import Path
from typing import Any

from forgeml.evaluation.base import BaseEvaluator
from forgeml.evaluation.results import EvalResult
from forgeml.exceptions import EvaluationError

logger = logging.getLogger(__name__)

# Well-known benchmark suites shown when lm_eval is not installed
_COMMON_TASKS = [
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "mmlu",
    "truthfulqa_mc2",
    "winogrande",
    "gsm8k",
    "boolq",
    "piqa",
    "openbookqa",
]

# Curated popular benchmarks for quick reference
POPULAR_BENCHMARKS: list[str] = list(_COMMON_TASKS)


def _check_lm_eval_available() -> bool:
    """Check if lm_eval is importable without actually importing it."""
    return importlib.util.find_spec("lm_eval") is not None


def _ensure_model_type(model_path: str) -> None:
    """Patch config.json if ``model_type`` is missing but ``architectures`` is present.

    Unsloth's ``save_pretrained_merged()`` may omit ``model_type``, which
    causes ``AutoModelForCausalLM.from_pretrained()`` (used by lm-eval) to
    fail.  This helper infers the value from the first entry in
    ``architectures`` (e.g. ``"LlamaForCausalLM"`` -> ``"llama"``).
    """
    import json
    import re

    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return

    data = json.loads(config_path.read_text(encoding="utf-8"))
    if "model_type" in data:
        return

    architectures = data.get("architectures", [])
    if not architectures:
        return

    # Infer: "LlamaForCausalLM" -> strip "For*" suffix -> lowercase -> "llama"
    arch = architectures[0]
    match = re.match(r"^(.+?)For", arch)
    if match:
        model_type = match.group(1).lower()
        data["model_type"] = model_type
        config_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.warning(
            "Patched config.json: inferred model_type='%s' from architectures=%s",
            model_type,
            architectures,
        )


def _detect_adapter_dir(model_path: str) -> tuple[str, str] | None:
    """Detect if model_path is a PEFT adapter-only directory.

    Returns:
        (base_model, adapter_path) tuple if adapter-only, None otherwise.
    """
    import json

    path = Path(model_path)
    adapter_config = path / "adapter_config.json"
    if not adapter_config.is_file():
        return None

    # If config.json exists, it's likely a full model (or merged)
    if (path / "config.json").is_file():
        return None

    try:
        data = json.loads(adapter_config.read_text(encoding="utf-8"))
    except Exception:
        return None

    base_model = data.get("base_model_name_or_path")
    if not base_model:
        return None

    return (base_model, str(path))


def list_available_tasks() -> dict[str, list[str]]:
    """Return available lm-eval benchmark task groups with their subtasks.

    If lm_eval is installed, queries its task registry for group/subtask
    information.  Otherwise returns a static dict of common benchmarks.

    Returns:
        Dict mapping group names to lists of subtask names.
    """
    if not _check_lm_eval_available():
        return {t: [] for t in sorted(_COMMON_TASKS)}

    try:
        from lm_eval.tasks import TaskManager

        tm = TaskManager()
        groups: dict[str, list[str]] = {}
        # Build group -> subtask mapping from the task manager
        for task_name in sorted(tm.all_tasks):
            task_obj = tm.task_index.get(task_name)
            if task_obj is None:
                continue
            # task_obj can be a dict with "task" or "group" keys, or a string
            if isinstance(task_obj, dict):
                group = task_obj.get("group")
                if group:
                    groups.setdefault(group, []).append(task_name)
                else:
                    # Standalone task — treat as its own group
                    groups.setdefault(task_name, [])
            else:
                groups.setdefault(task_name, [])

        # If the task_index approach didn't populate well, fall back to
        # treating every task as a standalone entry
        if not groups:
            for t in sorted(tm.all_tasks):
                groups[t] = []

        return dict(sorted(groups.items()))
    except Exception:
        return {t: [] for t in sorted(_COMMON_TASKS)}


class LMEvalEvaluator(BaseEvaluator):
    """Evaluator wrapping EleutherAI's lm-evaluation-harness.

    Uses the ``lm_eval.simple_evaluate()`` Python API to run benchmarks
    against a HuggingFace model. The ``lm_eval`` package is lazy-imported
    only when ``evaluate()`` is called.
    """

    @property
    def name(self) -> str:
        return "lm-eval"

    def evaluate(
        self,
        model_path: str,
        *,
        tasks: list[str] | None = None,
        num_fewshot: int = 0,
        batch_size: int | str = 1,
        limit: int | None = None,
        **kwargs: Any,
    ) -> EvalResult:
        """Run lm-eval-harness benchmarks on a HuggingFace model.

        Args:
            model_path: Path or HF model name to evaluate.
            tasks: Benchmark task names (e.g. ["arc_challenge", "hellaswag"]).
            num_fewshot: Number of few-shot examples.
            batch_size: Batch size for evaluation (int or "auto").
            limit: Max samples per task (useful for quick testing).
            **kwargs: Additional arguments forwarded to simple_evaluate.

        Returns:
            EvalResult with aggregated metrics.

        Raises:
            EvaluationError: If lm_eval is not installed or evaluation fails.
        """
        if not _check_lm_eval_available():
            raise EvaluationError(
                "lm-eval-harness is not installed.\n"
                "Install it with: pip install lm-eval\n"
                "Or: pip install forgeml[eval]"
            )

        if not tasks:
            raise EvaluationError(
                "No evaluation tasks specified. "
                "Use --tasks to specify benchmarks (e.g. --tasks arc_challenge,hellaswag)."
            )

        try:
            from lm_eval import simple_evaluate
        except ImportError as exc:
            raise EvaluationError(
                "Failed to import lm_eval. Install it with: pip install lm-eval"
            ) from exc

        _ensure_model_type(model_path)

        # Detect adapter-only directories → use peft= model_args
        adapter_info = _detect_adapter_dir(model_path)
        if adapter_info:
            base_model, adapter_path = adapter_info
            model_args = f"pretrained={base_model},peft={adapter_path}"
            logger.info(
                "Detected PEFT adapter (base=%s), using peft model_args",
                base_model,
            )
        else:
            model_args = f"pretrained={model_path}"

        start = time.time()

        try:
            results = simple_evaluate(
                model="hf",
                model_args=model_args,
                tasks=tasks,
                num_fewshot=num_fewshot,
                batch_size=batch_size,
                limit=limit,
            )
        except Exception as exc:
            raise EvaluationError(f"lm-eval evaluation failed: {exc}") from exc

        duration = time.time() - start

        # Extract metrics from results
        metrics: dict[str, float] = {}
        task_results = results.get("results", {})
        for task_name, task_metrics in task_results.items():
            for metric_key, metric_val in task_metrics.items():
                if metric_key == "alias":
                    continue
                if isinstance(metric_val, (int, float)):
                    metrics[f"{task_name}/{metric_key}"] = float(metric_val)

        task_label = ", ".join(tasks)
        return EvalResult(
            task_name=f"lm-eval: {task_label}",
            metrics=metrics,
            model_path=model_path,
            duration_seconds=duration,
        )
