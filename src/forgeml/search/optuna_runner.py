"""Optuna hyperparameter search runner.

Wraps any backend's ``train()`` call in an Optuna study, mapping the
``search_space`` config to Optuna ``suggest_*`` calls.  Heavy imports
(``optuna``) are lazy-loaded.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import SearchError

if TYPE_CHECKING:
    from forgeml.backends.base import BaseBackend
    from forgeml.config.models import ForgeConfig, OptunaConfig

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result of a hyperparameter search."""

    best_params: dict[str, Any] = field(default_factory=dict)
    best_value: float = 0.0
    n_trials: int = 0
    completed_trials: int = 0
    pruned_trials: int = 0
    failed_trials: int = 0
    all_trials: list[dict[str, Any]] = field(default_factory=list)


def _suggest_param(
    trial: Any,
    name: str,
    spec: dict[str, Any],
) -> Any:
    """Map a search_space parameter spec to an Optuna ``suggest_*`` call.

    Supported spec formats::

        {"type": "float", "low": 1e-5, "high": 1e-2, "log": true}
        {"type": "int", "low": 1, "high": 10}
        {"type": "categorical", "choices": ["cosine", "linear"]}

    Args:
        trial: Optuna trial object.
        name: Parameter name.
        spec: Parameter specification dict.

    Returns:
        Suggested parameter value.

    Raises:
        SearchError: If the spec type is unsupported.
    """
    param_type = spec.get("type", "float")

    if param_type == "float":
        return trial.suggest_float(
            name,
            float(spec["low"]),
            float(spec["high"]),
            log=spec.get("log", False),
        )
    elif param_type == "int":
        return trial.suggest_int(
            name,
            int(spec["low"]),
            int(spec["high"]),
            log=spec.get("log", False),
        )
    elif param_type == "categorical":
        choices = spec.get("choices", [])
        if not choices:
            raise SearchError(f"Categorical param '{name}' has no choices.")
        return trial.suggest_categorical(name, choices)
    else:
        raise SearchError(f"Unsupported search_space type '{param_type}' for param '{name}'.")


def _apply_params_to_config(
    config: ForgeConfig,
    params: dict[str, Any],
) -> ForgeConfig:
    """Apply suggested parameters to a deep copy of the config.

    Maps known parameter names to the corresponding config fields.
    """
    cfg = config.model_copy(deep=True)

    param_mapping: dict[str, tuple[str, str]] = {
        "learning_rate": ("training", "learning_rate"),
        "batch_size": ("training", "batch_size"),
        "epochs": ("training", "epochs"),
        "warmup_steps": ("training", "warmup_steps"),
        "weight_decay": ("training", "weight_decay"),
        "gradient_accumulation_steps": ("training", "gradient_accumulation_steps"),
        "lr_scheduler": ("training", "lr_scheduler"),
        "lora_rank": ("lora", "rank"),
        "lora_alpha": ("lora", "alpha"),
        "lora_dropout": ("lora", "dropout"),
        "max_seq_length": ("training", "max_seq_length"),
    }

    for name, value in params.items():
        if name in param_mapping:
            section, field_name = param_mapping[name]
            section_obj = getattr(cfg, section)
            setattr(section_obj, field_name, value)
        else:
            logger.warning("Unknown search param '%s', skipping.", name)

    return cfg


def _create_sampler(optuna_config: OptunaConfig) -> Any:
    """Create an Optuna sampler from config."""
    import optuna

    sampler_name = optuna_config.sampler
    if sampler_name == "tpe":
        return optuna.samplers.TPESampler()
    elif sampler_name == "random":
        return optuna.samplers.RandomSampler()
    elif sampler_name == "grid":
        # Grid sampler needs the search space upfront
        search_space_for_grid: dict[str, list[Any]] = {}
        for name, spec in optuna_config.search_space.items():
            if spec.get("type") == "categorical":
                search_space_for_grid[name] = spec.get("choices", [])
            else:
                # For non-categorical, grid sampler isn't ideal; fall back to TPE
                logger.warning(
                    "Grid sampler with non-categorical param '%s', using TPE instead.", name
                )
                return optuna.samplers.TPESampler()
        return optuna.samplers.GridSampler(search_space_for_grid)
    else:
        return optuna.samplers.TPESampler()


def _create_pruner(optuna_config: OptunaConfig) -> Any:
    """Create an Optuna pruner from config."""
    import optuna

    pruner_name = optuna_config.pruner
    if pruner_name == "median":
        return optuna.pruners.MedianPruner()
    elif pruner_name == "hyperband":
        return optuna.pruners.HyperbandPruner()
    elif pruner_name == "none":
        return optuna.pruners.NopPruner()
    else:
        return optuna.pruners.MedianPruner()


class OptunaSearchRunner:
    """Runs hyperparameter search using Optuna across any backend.

    Usage::

        runner = OptunaSearchRunner(backend, config)
        result = runner.run(dataset, callbacks=...)
    """

    def __init__(self, backend: BaseBackend, config: ForgeConfig) -> None:
        self.backend = backend
        self.config = config
        self.optuna_config: OptunaConfig = config.optuna  # type: ignore[assignment]

        if self.optuna_config is None:
            raise SearchError("OptunaConfig is not set in the config.")

    def run(
        self,
        dataset: Any,
        val_dataset: Any = None,
        callbacks: list[Any] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
    ) -> SearchResult:
        """Execute the hyperparameter search.

        Args:
            dataset: Loaded/processed dataset.
            callbacks: Optional training callbacks.
            log_file: Optional log file path.
            quiet: Suppress output.
            run_id: Optional run identifier prefix.

        Returns:
            SearchResult with best params and trial history.

        Raises:
            SearchError: If optuna is not installed or search fails.
        """
        try:
            import optuna
        except ImportError as exc:
            raise SearchError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[optuna]'"
            ) from exc

        oc = self.optuna_config
        # Warn if optimizing an eval metric without validation data
        if val_dataset is None and oc.metric.startswith("eval"):
            logger.warning(
                "Metric '%s' requires validation data but no val_dataset was provided. "
                "Set dataset.val_split or dataset.split to include a validation set. "
                "Falling back to training metrics.",
                oc.metric,
            )

        sampler = _create_sampler(oc)
        pruner = _create_pruner(oc)

        study = optuna.create_study(
            direction=oc.direction,
            sampler=sampler,
            pruner=pruner,
        )

        trial_results: list[dict[str, Any]] = []

        def objective(trial: optuna.Trial) -> float:
            # Suggest hyperparameters
            params: dict[str, Any] = {}
            for name, spec in oc.search_space.items():
                params[name] = _suggest_param(trial, name, spec)

            # Apply params to config copy
            trial_config = _apply_params_to_config(self.config, params)

            trial_run_id = f"{run_id or 'search'}_trial{trial.number}"

            try:
                train_kwargs: dict[str, Any] = {
                    "config": trial_config,
                    "dataset": dataset,
                    "callbacks": callbacks,
                    "log_file": log_file,
                    "quiet": True,  # Always quiet during search
                    "run_id": trial_run_id,
                }
                if val_dataset is not None:
                    train_kwargs["val_dataset"] = val_dataset
                result = self.backend.train(**train_kwargs)

                # Extract the metric — resolve across naming conventions
                # LLM backends use eval_* prefix, ML backends use val_* prefix
                metric_value = result.metrics.get(oc.metric)
                if metric_value is None:
                    # Strip known prefixes to get the base metric name
                    base = oc.metric
                    for prefix in ("eval_", "val_", "train_", "cv_"):
                        if base.startswith(prefix):
                            base = base[len(prefix):]
                            break

                    # Try prefix variants — but don't cross eval↔train boundary
                    is_eval_metric = oc.metric.startswith("eval_") or oc.metric.startswith("val_")
                    aliases = [oc.metric, f"eval_{base}", f"val_{base}", base]
                    if not is_eval_metric:
                        aliases.extend([f"train_{base}", f"cv_{base}_mean"])
                    for alias in aliases:
                        metric_value = result.metrics.get(alias)
                        if metric_value is not None:
                            break

                if metric_value is None:
                    raise SearchError(
                        f"Metric '{oc.metric}' not found in training results. "
                        f"Available: {list(result.metrics.keys())}"
                    )

                trial_results.append(
                    {
                        "trial": trial.number,
                        "params": params,
                        "value": float(metric_value),
                        "status": "completed",
                    }
                )

                return float(metric_value)

            except SearchError:
                raise
            except Exception as exc:
                logger.warning("Trial %d failed: %s", trial.number, exc)
                trial_results.append(
                    {
                        "trial": trial.number,
                        "params": params,
                        "value": None,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                raise optuna.TrialPruned() from exc

        try:
            study.optimize(
                objective,
                n_trials=oc.n_trials,
                timeout=oc.timeout,
            )
        except Exception as exc:
            if not study.trials:
                raise SearchError(f"Search failed with no completed trials: {exc}") from exc
            logger.warning("Search ended early: %s", exc)

        # Gather results
        completed = [t for t in study.trials if t.state.name == "COMPLETE"]
        pruned = [t for t in study.trials if t.state.name == "PRUNED"]
        failed = [t for t in study.trials if t.state.name == "FAIL"]

        best_params: dict[str, Any] = {}
        best_value = 0.0
        if completed:
            best_params = study.best_params
            best_value = study.best_value

        return SearchResult(
            best_params=best_params,
            best_value=best_value,
            n_trials=len(study.trials),
            completed_trials=len(completed),
            pruned_trials=len(pruned),
            failed_trials=len(failed),
            all_trials=trial_results,
        )


def create_optuna_trainer_callback(trial: Any, metric: str = "eval_loss") -> Any:
    """Create a HuggingFace Trainer callback for Optuna pruning.

    This callback reports intermediate metric values to Optuna after each
    evaluation step, allowing the pruner to stop unpromising trials early.

    Args:
        trial: Optuna trial object.
        metric: Metric key to report from trainer logs.

    Returns:
        A ``transformers.TrainerCallback`` instance.

    Raises:
        SearchError: If transformers is not available.
    """
    try:
        from transformers import TrainerCallback, TrainerControl, TrainerState
        from transformers.training_args import TrainingArguments
    except ImportError as exc:
        raise SearchError(
            f"Missing required package: {exc}. Install with: pip install transformers"
        ) from exc

    try:
        import optuna
    except ImportError as exc:
        raise SearchError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[optuna]'"
        ) from exc

    class _OptunaPruningCallback(TrainerCallback):
        """HF Trainer callback that reports metrics to Optuna for pruning."""

        def on_evaluate(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            metrics: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            if metrics is None:
                return

            value = metrics.get(metric)
            if value is None:
                # Try with eval_ prefix
                value = metrics.get(f"eval_{metric}")
            if value is None:
                return

            step = state.global_step
            trial.report(float(value), step=step)

            if trial.should_prune():
                raise optuna.TrialPruned(f"Trial pruned at step {step} with {metric}={value:.6f}")

    return _OptunaPruningCallback()


# Hyperparameters supported for Optuna search with HF Trainer backends
SUPPORTED_HYPERPARAMS: list[str] = [
    "learning_rate",
    "batch_size",
    "epochs",
    "warmup_steps",
    "weight_decay",
    "gradient_accumulation_steps",
    "lr_scheduler",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "max_seq_length",
]
