"""Tabular data loading, preprocessing, and splitting.

Handles CSV and Parquet files with feature/target splitting,
missing value handling, categorical encoding, and train/val/test splitting.
Heavy dependencies (pandas, sklearn) are lazy-imported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import ConfigError, DataPipelineError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass
class TabularStats:
    """Statistics about a loaded tabular dataset."""

    total_rows: int = 0
    total_columns: int = 0
    feature_columns: int = 0
    target_column: str = ""
    missing_values: int = 0
    categorical_columns: int = 0
    numeric_columns: int = 0
    train_samples: int = 0
    val_samples: int = 0
    test_samples: int = 0
    warnings: list[str] = field(default_factory=list)


class TabularLoader:
    """Loader for tabular datasets (CSV, Parquet).

    Supports feature/target splitting, missing value handling,
    categorical encoding, and train/val/test splitting.
    """

    def load_tabular_data(
        self,
        *,
        path: str | None = None,
        target_column: str = "target",
        feature_columns: list[str] | None = None,
        categorical_columns: list[str] | None = None,
        missing_strategy: str = "mean",
        val_split: float = 0.2,
        test_split: float = 0.0,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Load a tabular dataset from a CSV or Parquet file.

        Args:
            path: Path to a CSV or Parquet file.
            target_column: Name of the target/label column.
            feature_columns: Optional list of feature column names to use.
                If None, all columns except target_column are used.
            categorical_columns: Optional list of categorical column names
                to encode.
            missing_strategy: Strategy for handling missing values:
                "mean", "median", "mode", or "drop".
            val_split: Fraction for validation split (0.0-1.0).
            test_split: Fraction for test split (0.0-1.0).
            max_samples: Maximum number of rows to load.
            seed: Random seed for splitting.

        Returns:
            Dict with keys:
                - "X_train": training features (numpy array)
                - "y_train": training labels (numpy array)
                - "X_val": validation features (or None)
                - "y_val": validation labels (or None)
                - "X_test": test features (or None)
                - "y_test": test labels (or None)
                - "feature_names": list of feature column names
                - "target_name": target column name
                - "label_encoder": label encoder (for classification) or None
                - "stats": TabularStats object

        Raises:
            ConfigError: If path is not provided or target column is missing.
            DataPipelineError: If file format is unsupported or loading fails.
        """
        if not path:
            raise ConfigError(
                "Tabular dataset configuration must specify 'path' (local CSV or Parquet file)."
            )

        file_path = Path(path)
        if not file_path.exists():
            raise DataPipelineError(f"Data file not found: {file_path}")

        # Load data
        df = self._load_file(file_path)

        # Limit samples
        if max_samples and max_samples > 0 and len(df) > max_samples:
            df = df.head(max_samples)

        # Validate target column
        if target_column not in df.columns:
            raise ConfigError(
                f"Target column '{target_column}' not found in data. "
                f"Available columns: {list(df.columns)}"
            )

        stats = TabularStats(
            total_rows=len(df),
            total_columns=len(df.columns),
            target_column=target_column,
        )

        # Select feature columns
        if feature_columns:
            missing = [c for c in feature_columns if c not in df.columns]
            if missing:
                raise ConfigError(
                    f"Feature columns not found: {missing}. Available: {list(df.columns)}"
                )
            feature_cols = feature_columns
        else:
            feature_cols = [c for c in df.columns if c != target_column]

        stats.feature_columns = len(feature_cols)

        # Handle missing values
        import pandas as pd

        missing_count = int(df[feature_cols].isna().sum().sum())
        stats.missing_values = missing_count

        if missing_count > 0:
            df = self._handle_missing(df, feature_cols, missing_strategy)
            stats.warnings.append(
                f"{missing_count} missing values handled with '{missing_strategy}' strategy."
            )

        # Detect and encode categorical columns
        if categorical_columns:
            cat_cols = [c for c in categorical_columns if c in feature_cols]
        else:
            cat_cols = [
                c
                for c in feature_cols
                if df[c].dtype == "object" or isinstance(df[c].dtype, pd.CategoricalDtype)
            ]

        stats.categorical_columns = len(cat_cols)
        stats.numeric_columns = len(feature_cols) - len(cat_cols)

        label_encoder = None
        if cat_cols:
            df, label_encoder = self._encode_categoricals(df, cat_cols)

        # Split features and target
        import numpy as np

        X = df[feature_cols].values.astype(np.float64)  # noqa: N806
        y = df[target_column].values

        # Encode target if it's string/object type
        target_label_encoder = None
        if y.dtype == object or (hasattr(y.dtype, "kind") and y.dtype.kind in ("U", "S", "O")):
            from sklearn.preprocessing import LabelEncoder as SkLabelEncoder

            target_label_encoder = SkLabelEncoder()
            y = target_label_encoder.fit_transform(y)

        # Split data
        X_train, y_train = X, y  # noqa: N806
        X_val, y_val = None, None  # noqa: N806
        X_test, y_test = None, None  # noqa: N806

        total_split = val_split + test_split
        if total_split > 0.0 and total_split < 1.0:
            from sklearn.model_selection import train_test_split

            # First split off test
            if test_split > 0.0:
                X_train, X_test, y_train, y_test = train_test_split(  # noqa: N806
                    X_train,
                    y_train,
                    test_size=test_split,
                    random_state=seed,
                )

            # Then split off val from remaining
            if val_split > 0.0:
                adjusted_val = val_split / (1.0 - test_split) if test_split > 0.0 else val_split
                adjusted_val = min(adjusted_val, 0.99)
                X_train, X_val, y_train, y_val = train_test_split(  # noqa: N806
                    X_train,
                    y_train,
                    test_size=adjusted_val,
                    random_state=seed,
                )

        stats.train_samples = len(X_train)
        stats.val_samples = len(X_val) if X_val is not None else 0
        stats.test_samples = len(X_test) if X_test is not None else 0

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "feature_names": feature_cols,
            "target_name": target_column,
            "label_encoder": target_label_encoder,
            "stats": stats,
        }

    def _load_file(self, file_path: Path) -> Any:
        """Load a CSV or Parquet file into a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise DataPipelineError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[tabular]'"
            ) from exc

        suffix = file_path.suffix.lower()
        try:
            if suffix == ".csv":
                return pd.read_csv(str(file_path))
            elif suffix in (".parquet", ".pq"):
                return pd.read_parquet(str(file_path))
            else:
                raise DataPipelineError(
                    f"Unsupported file format: '{suffix}'. Supported formats: .csv, .parquet"
                )
        except DataPipelineError:
            raise
        except Exception as exc:
            raise DataPipelineError(f"Failed to load '{file_path}': {exc}") from exc

    def _handle_missing(self, df: Any, feature_cols: list[str], strategy: str) -> Any:
        """Handle missing values in feature columns."""

        if strategy == "drop":
            df = df.dropna(subset=feature_cols)
        elif strategy == "mean":
            numeric_cols = df[feature_cols].select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            # Fill remaining (non-numeric) with mode
            remaining = [c for c in feature_cols if c not in numeric_cols]
            for c in remaining:
                if df[c].isna().any():
                    mode_val = df[c].mode()
                    df[c] = df[c].fillna(mode_val.iloc[0] if len(mode_val) > 0 else "")
        elif strategy == "median":
            numeric_cols = df[feature_cols].select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            remaining = [c for c in feature_cols if c not in numeric_cols]
            for c in remaining:
                if df[c].isna().any():
                    mode_val = df[c].mode()
                    df[c] = df[c].fillna(mode_val.iloc[0] if len(mode_val) > 0 else "")
        elif strategy == "mode":
            for c in feature_cols:
                if df[c].isna().any():
                    mode_val = df[c].mode()
                    df[c] = df[c].fillna(mode_val.iloc[0] if len(mode_val) > 0 else "")

        return df

    def _encode_categoricals(self, df: Any, cat_cols: list[str]) -> tuple[Any, dict[str, Any]]:
        """Encode categorical columns using label encoding."""
        from sklearn.preprocessing import LabelEncoder

        encoders: dict[str, Any] = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

        return df, encoders
