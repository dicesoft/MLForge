"""Classical ML evaluation metrics — classification and regression.

Provides accuracy, precision, recall, F1 (classification),
RMSE, MAE, R2, MAPE (regression), confusion matrix, and
cross-validation score aggregation. Heavy dependencies (sklearn)
are lazy-imported.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def evaluate_classification(
    y_true: Any,
    y_pred: Any,
    average: str = "weighted",
) -> dict[str, float]:
    """Compute classification metrics.

    Args:
        y_true: True labels (array-like).
        y_pred: Predicted labels (array-like).
        average: Averaging method for multi-class (default: "weighted").

    Returns:
        Dict with accuracy, precision, recall, f1 metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0.0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0.0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0.0)),
    }


def evaluate_regression(
    y_true: Any,
    y_pred: Any,
) -> dict[str, float]:
    """Compute regression metrics.

    Args:
        y_true: True values (array-like).
        y_pred: Predicted values (array-like).

    Returns:
        Dict with rmse, mae, r2, mape metrics.
    """
    import numpy as np
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE — handle zero values
    y_true_arr = np.array(y_true, dtype=np.float64)
    y_pred_arr = np.array(y_pred, dtype=np.float64)
    nonzero_mask = y_true_arr != 0
    if nonzero_mask.any():
        mape = float(
            np.mean(
                np.abs(
                    (y_true_arr[nonzero_mask] - y_pred_arr[nonzero_mask]) / y_true_arr[nonzero_mask]
                )
            )
            * 100
        )
    else:
        mape = 0.0

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
    }


def confusion_matrix_report(
    y_true: Any,
    y_pred: Any,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a confusion matrix and classification report.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        labels: Optional list of class label names.

    Returns:
        Dict with "matrix" (2D list), "labels" (list), and "report" (str).
    """
    from sklearn.metrics import classification_report, confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0.0)

    return {
        "matrix": cm.tolist(),
        "labels": labels or list(range(cm.shape[0])),
        "report": report,
    }


def cross_validation_summary(cv_scores: Any) -> dict[str, float]:
    """Summarize cross-validation scores.

    Args:
        cv_scores: Array of cross-validation scores from sklearn.

    Returns:
        Dict with mean, std, min, max of CV scores.
    """
    import numpy as np

    scores = np.array(cv_scores)
    return {
        "cv_mean": float(np.mean(scores)),
        "cv_std": float(np.std(scores)),
        "cv_min": float(np.min(scores)),
        "cv_max": float(np.max(scores)),
    }
