"""CatBoost backend for tabular classification and regression."""

from __future__ import annotations

import importlib.util
import json
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import TabularBackend
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


class CatBoostBackend(TabularBackend):
    """CatBoost training backend for tabular data.

    Uses CatBoostClassifier/CatBoostRegressor with native categorical
    column support and automatic handling of categorical features.
    """

    extra_name = "catboost"
    priority = 30

    @property
    def name(self) -> str:
        return "catboost"

    @property
    def supported_tasks(self) -> list[str]:
        return ["tabular/classification", "tabular/regression"]

    def check_requirements(self) -> bool:
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("catboost", "pandas", "numpy")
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
        """Train a CatBoost model on tabular data."""
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[catboost]'"
            ) from exc

        tabular_cfg = config.tabular
        if tabular_cfg is None:
            raise BackendError("TabularConfig is required for catboost backend.")

        problem_type = tabular_cfg.problem_type
        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            X_train = dataset["X_train"]  # noqa: N806
            y_train = dataset["y_train"]

            cb_params: dict[str, Any] = {
                "iterations": config.training.epochs,
                "learning_rate": config.training.learning_rate,
                "random_seed": config.training.seed,
                "verbose": 0 if quiet else 100,
                "train_dir": str(output_dir / "catboost_info"),
            }

            # Handle categorical features natively
            cat_cols = tabular_cfg.categorical_columns
            if cat_cols:
                feature_names = dataset.get("feature_names", [])
                cat_indices = [feature_names.index(c) for c in cat_cols if c in feature_names]
                if cat_indices:
                    cb_params["cat_features"] = cat_indices

            if problem_type == "classification":
                model = CatBoostClassifier(**cb_params)
            elif problem_type == "regression":
                model = CatBoostRegressor(**cb_params)
            else:
                raise BackendError(f"Unsupported problem type '{problem_type}' for catboost.")

            # Fit with optional eval set
            fit_kwargs: dict[str, Any] = {}
            X_val = dataset.get("X_val")  # noqa: N806
            y_val = dataset.get("y_val")
            if X_val is not None and y_val is not None:
                fit_kwargs["eval_set"] = (X_val, y_val)
                early_patience = config.training.early_stopping_patience
                if early_patience:
                    fit_kwargs["early_stopping_rounds"] = early_patience

            model.fit(X_train, y_train, **fit_kwargs)

            # Save model
            model_save_path = str(output_dir / "model.cbm")
            model.save_model(model_save_path)

            # Save metadata
            feature_names = dataset.get("feature_names", [])
            meta_path = output_dir / "model_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "algorithm": "catboost",
                        "problem_type": problem_type,
                        "feature_names": feature_names,
                        "target_name": dataset.get("target_name", "target"),
                    }
                ),
                encoding="utf-8",
            )

            duration = time.time() - start_time
            scoring = "accuracy" if problem_type == "classification" else "r2"
            metrics: dict[str, float] = {}

            train_score = model.score(X_train, y_train)
            metrics[f"train_{scoring}"] = float(train_score)

            if X_val is not None and y_val is not None:
                val_score = model.score(X_val, y_val)
                metrics[f"val_{scoring}"] = float(val_score)

            X_test = dataset.get("X_test")  # noqa: N806
            y_test = dataset.get("y_test")
            if X_test is not None and y_test is not None:
                test_score = model.score(X_test, y_test)
                metrics[f"test_{scoring}"] = float(test_score)

            for cb in callbacks:
                cb.on_epoch_end(epoch=1, metrics=metrics)
            for cb in callbacks:
                cb.on_save(path=model_save_path)

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"CatBoost training failed: {exc}") from exc

    def predict(self, model_path: str, data: Any) -> Any:
        """Run inference with CatBoost model."""
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(model_path)
        return model.predict(data)

    def feature_importance(self, model_path: str) -> dict[str, float]:
        """Extract feature importance from CatBoost model."""
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(model_path)

        importance = model.get_feature_importance()
        model_dir = Path(model_path).parent
        meta_path = model_dir / "model_meta.json"

        feature_names: list[str] = []
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            feature_names = meta.get("feature_names", [])

        if feature_names and len(feature_names) == len(importance):
            return dict(zip(feature_names, [float(v) for v in importance]))

        return {f"feature_{i}": float(v) for i, v in enumerate(importance)}

    def export_model(self, model_path: str, output_path: str, fmt: str = "cbm") -> str:
        """Export CatBoost model."""
        import shutil

        if fmt in ("cbm", "json"):
            shutil.copy2(model_path, output_path)
            return output_path
        else:
            raise BackendError(f"Unsupported export format: '{fmt}'")

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """CatBoost uses minimal resources."""
        return {
            "vram_mb": 0,
            "disk_mb": 100,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("catboost", CatBoostBackend)
