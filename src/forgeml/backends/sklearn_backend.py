"""Scikit-learn backend for tabular classification and regression."""

from __future__ import annotations

import importlib.util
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

_ALGORITHMS: dict[str, str] = {
    "random_forest": "RandomForest",
    "gradient_boosting": "GradientBoosting",
    "svm": "SVM",
    "logistic_regression": "LogisticRegression",
    "knn": "KNN",
}


class SklearnBackend(TabularBackend):
    """Scikit-learn training backend for tabular data.

    Supports RandomForest, GradientBoosting, SVM, LogisticRegression, and KNN
    for both classification and regression tasks.
    """

    extra_name = "tabular"
    priority = 0

    @property
    def name(self) -> str:
        return "sklearn"

    @property
    def supported_tasks(self) -> list[str]:
        return ["tabular/classification", "tabular/regression"]

    def check_requirements(self) -> bool:
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("sklearn", "pandas", "numpy")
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
        """Train a scikit-learn model on tabular data.

        Args:
            config: Full ForgeML configuration.
            dataset: Tabular dataset dict from TabularLoader.
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress output.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

        Returns:
            TrainResult with model path and metrics.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        try:
            import joblib
            import numpy as np
            from sklearn.model_selection import cross_val_score
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[tabular]'"
            ) from exc

        tabular_cfg = config.tabular
        if tabular_cfg is None:
            raise BackendError("TabularConfig is required for sklearn backend.")

        algorithm = tabular_cfg.algorithm
        problem_type = tabular_cfg.problem_type
        cv_folds = tabular_cfg.cv_folds

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            X_train = dataset["X_train"]  # noqa: N806
            y_train = dataset["y_train"]

            # Create model
            model = self._create_model(algorithm, problem_type, config)

            # Cross-validation
            scoring = "accuracy" if problem_type == "classification" else "r2"
            cv_scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=min(cv_folds, len(X_train)),
                scoring=scoring,
            )

            # Train final model on full training set
            model.fit(X_train, y_train)

            # Save model
            model_save_path = str(output_dir / "model.joblib")
            joblib.dump(model, model_save_path)

            # Save feature names
            feature_names = dataset.get("feature_names", [])
            import json

            meta_path = output_dir / "model_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "algorithm": algorithm,
                        "problem_type": problem_type,
                        "feature_names": feature_names,
                        "target_name": dataset.get("target_name", "target"),
                    }
                ),
                encoding="utf-8",
            )

            duration = time.time() - start_time
            metrics: dict[str, float] = {
                f"cv_{scoring}_mean": float(np.mean(cv_scores)),
                f"cv_{scoring}_std": float(np.std(cv_scores)),
            }

            # Evaluate on val set if available
            X_val = dataset.get("X_val")  # noqa: N806
            y_val = dataset.get("y_val")
            if X_val is not None and y_val is not None:
                val_score = model.score(X_val, y_val)
                metrics[f"val_{scoring}"] = float(val_score)

            # Evaluate on test set if available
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
            raise BackendError(f"Sklearn training failed: {exc}") from exc

    def _create_model(self, algorithm: str, problem_type: str, config: Any) -> Any:
        """Create a scikit-learn model based on algorithm and problem type."""
        if problem_type == "classification":
            return self._create_classifier(algorithm)
        elif problem_type == "regression":
            return self._create_regressor(algorithm)
        else:
            raise BackendError(f"Unsupported problem type '{problem_type}' for sklearn backend.")

    def _create_classifier(self, algorithm: str) -> Any:
        """Create a classification model."""
        if algorithm == "random_forest":
            from sklearn.ensemble import RandomForestClassifier

            return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif algorithm == "gradient_boosting":
            from sklearn.ensemble import GradientBoostingClassifier

            return GradientBoostingClassifier(n_estimators=100, random_state=42)
        elif algorithm == "svm":
            from sklearn.svm import SVC

            return SVC(random_state=42)
        elif algorithm == "logistic_regression":
            from sklearn.linear_model import LogisticRegression

            return LogisticRegression(max_iter=1000, random_state=42)
        elif algorithm == "knn":
            from sklearn.neighbors import KNeighborsClassifier

            return KNeighborsClassifier()
        else:
            raise BackendError(
                f"Unknown sklearn algorithm '{algorithm}'. Supported: {list(_ALGORITHMS.keys())}"
            )

    def _create_regressor(self, algorithm: str) -> Any:
        """Create a regression model."""
        if algorithm == "random_forest":
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        elif algorithm == "gradient_boosting":
            from sklearn.ensemble import GradientBoostingRegressor

            return GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif algorithm == "svm":
            from sklearn.svm import SVR

            return SVR()
        elif algorithm == "logistic_regression":
            from sklearn.linear_model import LinearRegression

            return LinearRegression()
        elif algorithm == "knn":
            from sklearn.neighbors import KNeighborsRegressor

            return KNeighborsRegressor()
        else:
            raise BackendError(
                f"Unknown sklearn algorithm '{algorithm}'. Supported: {list(_ALGORITHMS.keys())}"
            )

    def predict(self, model_path: str, data: Any) -> Any:
        """Run inference on tabular data."""
        import joblib

        model = joblib.load(model_path)
        return model.predict(data)

    def feature_importance(self, model_path: str) -> dict[str, float]:
        """Extract feature importance from a trained model."""
        import json

        import joblib

        model = joblib.load(model_path)
        model_dir = Path(model_path).parent
        meta_path = model_dir / "model_meta.json"

        feature_names: list[str] = []
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            feature_names = meta.get("feature_names", [])

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            import numpy as np

            importances = np.abs(model.coef_).flatten()
        else:
            return {}

        if feature_names and len(feature_names) == len(importances):
            return dict(zip(feature_names, [float(v) for v in importances]))

        return {f"feature_{i}": float(v) for i, v in enumerate(importances)}

    def export_model(self, model_path: str, output_path: str, fmt: str = "joblib") -> str:
        """Export sklearn model."""
        import shutil

        if fmt == "joblib":
            shutil.copy2(model_path, output_path)
            return output_path
        elif fmt == "pickle":
            import pickle

            import joblib

            model = joblib.load(model_path)
            with open(output_path, "wb") as f:
                pickle.dump(model, f)
            return output_path
        else:
            raise BackendError(f"Unsupported export format: '{fmt}'")

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Classical ML models use minimal resources."""
        return {
            "vram_mb": 0,
            "disk_mb": 100,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("sklearn", SklearnBackend)
