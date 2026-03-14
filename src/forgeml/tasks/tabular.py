"""Tabular task type registrations."""

from forgeml.tasks.registry import register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType

# tabular/classification — Classical ML classification
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TABULAR, subtask="classification"),
        description="Tabular classification with scikit-learn, XGBoost, LightGBM, or CatBoost.",
        default_backend="sklearn",
        supported_formats=("csv", "parquet"),
    )
)

# tabular/regression — Classical ML regression
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TABULAR, subtask="regression"),
        description="Tabular regression with scikit-learn, XGBoost, LightGBM, or CatBoost.",
        default_backend="sklearn",
        supported_formats=("csv", "parquet"),
    )
)

# tabular/timeseries — Time series forecasting
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TABULAR, subtask="timeseries"),
        description="Time series forecasting with Prophet.",
        default_backend="prophet",
        supported_formats=("csv", "parquet"),
    )
)
