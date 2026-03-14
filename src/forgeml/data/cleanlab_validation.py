"""Cleanlab data validation integration.

Thin wrapper around the Cleanlab library for finding label issues,
near-duplicates, and outliers in datasets.  All heavy imports are lazy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import DataPipelineError

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Structured result of data quality validation."""

    label_issues: list[int] = field(default_factory=list)
    label_issue_scores: list[float] = field(default_factory=list)
    near_duplicates: list[tuple[int, int]] = field(default_factory=list)
    outlier_indices: list[int] = field(default_factory=list)
    overall_quality_score: float = 1.0
    num_samples: int = 0
    summary: dict[str, Any] = field(default_factory=dict)


def find_label_issues(
    labels: np.ndarray,
    pred_probs: np.ndarray,
) -> ValidationResult:
    """Find mislabelled examples using Cleanlab.

    Args:
        labels: 1-D array of integer class labels.
        pred_probs: 2-D array of predicted class probabilities (n_samples x n_classes).

    Returns:
        ValidationResult with label issue indices and scores.

    Raises:
        DataPipelineError: If cleanlab is not installed or analysis fails.
    """
    try:
        from cleanlab.filter import find_label_issues as _find_issues
        from cleanlab.rank import get_label_quality_scores
    except ImportError as exc:
        raise DataPipelineError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[cleanlab]'"
        ) from exc

    try:
        import numpy as np

        issue_mask = _find_issues(labels=labels, pred_probs=pred_probs)
        issue_indices = np.where(issue_mask)[0].tolist()
        scores = get_label_quality_scores(labels=labels, pred_probs=pred_probs).tolist()

        result = ValidationResult(
            label_issues=issue_indices,
            label_issue_scores=scores,
            num_samples=len(labels),
            overall_quality_score=float(np.mean(scores)) if scores else 1.0,
        )
        result.summary["num_label_issues"] = len(issue_indices)
        result.summary["pct_label_issues"] = (
            len(issue_indices) / len(labels) * 100 if len(labels) > 0 else 0.0
        )
        return result

    except Exception as exc:
        raise DataPipelineError(f"Cleanlab label issue analysis failed: {exc}") from exc


def find_near_duplicates(
    features: np.ndarray,
    threshold: float = 0.1,
) -> list[tuple[int, int]]:
    """Find near-duplicate sample pairs using Cleanlab.

    Args:
        features: 2-D array of feature embeddings (n_samples x n_features).
        threshold: Distance threshold for near-duplicate detection.

    Returns:
        List of (index_a, index_b) pairs that are near-duplicates.

    Raises:
        DataPipelineError: If cleanlab is not installed or analysis fails.
    """
    try:
        from cleanlab.datalab import Datalab
    except ImportError as exc:
        raise DataPipelineError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[cleanlab]'"
        ) from exc

    try:
        import numpy as np

        # Use Datalab for near-duplicate detection
        dataset_dict = {
            "label": np.zeros(len(features), dtype=int).tolist(),
        }
        lab = Datalab(data=dataset_dict, label_name="label")
        lab.find_issues(features=features, issue_types={"near_duplicate": {}})

        issues = lab.get_issues("near_duplicate")
        dup_mask = issues["is_near_duplicate_issue"].values
        dup_indices = np.where(dup_mask)[0]

        pairs: list[tuple[int, int]] = []
        if "near_duplicate_sets" in issues.columns:
            sets_col = issues["near_duplicate_sets"]
            seen: set[frozenset[int]] = set()
            for idx in dup_indices:
                dup_set = sets_col.iloc[idx]
                if isinstance(dup_set, (list, set)):
                    key = frozenset(dup_set)
                    if key not in seen:
                        seen.add(key)
                        sorted_set = sorted(dup_set)
                        for i in range(len(sorted_set)):
                            for j in range(i + 1, len(sorted_set)):
                                pairs.append((sorted_set[i], sorted_set[j]))

        return pairs

    except Exception as exc:
        raise DataPipelineError(f"Cleanlab near-duplicate detection failed: {exc}") from exc


def find_outliers(
    features: np.ndarray,
    labels: np.ndarray | None = None,
) -> list[int]:
    """Find outlier samples using Cleanlab.

    Args:
        features: 2-D array of feature embeddings (n_samples x n_features).
        labels: Optional 1-D array of integer class labels.

    Returns:
        List of outlier sample indices.

    Raises:
        DataPipelineError: If cleanlab is not installed or analysis fails.
    """
    try:
        from cleanlab.datalab import Datalab
    except ImportError as exc:
        raise DataPipelineError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[cleanlab]'"
        ) from exc

    try:
        import numpy as np

        if labels is not None:
            dataset_dict = {"label": labels.tolist()}
            lab = Datalab(data=dataset_dict, label_name="label")
        else:
            dataset_dict = {"label": np.zeros(len(features), dtype=int).tolist()}
            lab = Datalab(data=dataset_dict, label_name="label")

        lab.find_issues(features=features, issue_types={"outlier": {}})
        issues = lab.get_issues("outlier")
        outlier_mask = issues["is_outlier_issue"].values
        return np.where(outlier_mask)[0].tolist()

    except Exception as exc:
        raise DataPipelineError(f"Cleanlab outlier detection failed: {exc}") from exc
