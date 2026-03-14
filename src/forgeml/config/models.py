"""Pydantic v2 configuration models for ForgeML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)


class TaskConfig(BaseModel):
    """Task type configuration."""

    model_config = ConfigDict(extra="forbid")

    type: str

    @field_validator("type")
    @classmethod
    def validate_task_type(cls, v: str) -> str:
        parts = v.strip().split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"Invalid task type format: '{v}'. Expected 'modality/subtask' (e.g., 'text/chat')."
            )
        return v.strip()


class ModelConfig(BaseModel):
    """Model configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str
    quantization: str | None = None
    dtype: str | None = None
    trust_remote_code: bool = False
    max_seq_length: int | None = None
    reward_model: str | None = None
    num_labels: int | None = None
    classifier_dropout: float | None = None
    vae: str | None = None
    freeze_vision: bool | None = None


class LoRAConfig(BaseModel):
    """LoRA adapter configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    rank: int = 16
    alpha: int = 32
    target_modules: list[str] | None = None
    dropout: float = 0.0

    @field_validator("rank")
    @classmethod
    def validate_rank(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"LoRA rank must be positive, got {v}.")
        return v

    @field_validator("alpha")
    @classmethod
    def validate_alpha(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {v}.")
        return v

    @field_validator("dropout")
    @classmethod
    def validate_dropout(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            raise ValueError(f"LoRA dropout must be between 0.0 and 1.0, got {v}.")
        return v


class TrainingConfig(BaseModel):
    """Training hyperparameter configuration."""

    model_config = ConfigDict(extra="forbid")

    method: str = "auto"
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    weight_decay: float = 0.01
    lr_scheduler: str = "cosine"
    fp16: bool = False
    bf16: bool = False
    seed: int = 42
    beta: float | None = None
    max_train_steps: int | None = None
    early_stopping_patience: int | None = None
    early_stopping_metric: str | None = None
    mixed_precision: str | None = None
    image_size: int | None = None
    eval_strategy: str | None = None  # "epoch" or "steps"
    eval_steps: int | None = None  # eval every N steps
    max_target_length: int | None = None  # max tokens for target/output (seq2seq tasks)

    @field_validator("eval_strategy")
    @classmethod
    def validate_eval_strategy(cls, v: str | None) -> str | None:
        if v is not None and v not in ("epoch", "steps"):
            raise ValueError(f"eval_strategy must be 'epoch' or 'steps', got '{v}'.")
        return v

    @field_validator("eval_steps")
    @classmethod
    def validate_eval_steps(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"eval_steps must be positive, got {v}.")
        return v

    @field_validator("epochs")
    @classmethod
    def validate_epochs(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Epochs must be positive, got {v}.")
        return v

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Batch size must be positive, got {v}.")
        return v

    @field_validator("learning_rate")
    @classmethod
    def validate_learning_rate(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Learning rate must be positive, got {v}.")
        return v

    @field_validator("gradient_accumulation_steps")
    @classmethod
    def validate_gradient_accumulation(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Gradient accumulation steps must be positive, got {v}.")
        return v

    @field_validator("max_seq_length")
    @classmethod
    def validate_max_seq_length(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Max sequence length must be positive, got {v}.")
        return v


class DatasetConfig(BaseModel):
    """Dataset configuration."""

    model_config = ConfigDict(extra="allow")

    path: str | None = None
    name: str | None = None
    subset: str | None = None
    format: str | None = None
    split: str = "train"
    columns: dict[str, str] | None = None
    max_samples: int | None = None  # Limit number of samples
    min_per_class: int | None = None  # Minimum samples per class for balanced sampling
    streaming: bool = False  # Use streaming mode for partial download
    trust_remote_code: bool = False  # Needed for datasets with custom loading scripts
    num_classes: int | None = None  # Limit number of classes used
    val_split: float | str | None = None  # 0.0-1.0 fraction or HF split name
    test_split: float | str | None = None  # 0.0-1.0 fraction or HF split name

    @field_validator("num_classes")
    @classmethod
    def validate_num_classes(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"num_classes must be positive, got {v}.")
        return v

    @field_validator("val_split")
    @classmethod
    def validate_val_split(cls, v: float | str | None) -> float | str | None:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if v <= 0.0 or v >= 1.0:
                raise ValueError(
                    f"val_split fraction must be between 0.0 and 1.0 (exclusive), got {v}."
                )
        return v

    @field_validator("test_split")
    @classmethod
    def validate_test_split(cls, v: float | str | None) -> float | str | None:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if v <= 0.0 or v >= 1.0:
                raise ValueError(
                    f"test_split fraction must be between 0.0 and 1.0 (exclusive), got {v}."
                )
        return v


class OutputConfig(BaseModel):
    """Output and checkpoint configuration."""

    model_config = ConfigDict(extra="forbid")

    dir: str = Field(default="./output", validate_default=True)
    save_steps: int = 100

    @field_validator("dir")
    @classmethod
    def resolve_output_dir(cls, v: str) -> str:
        return str(Path(v).resolve())

    save_total_limit: int = 3
    push_to_hub: bool = False

    @field_validator("save_steps")
    @classmethod
    def validate_save_steps(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Save steps must be positive, got {v}.")
        return v


class MonitoringConfig(BaseModel):
    """Monitoring and logging configuration."""

    model_config = ConfigDict(extra="forbid")

    tensorboard: bool = True
    log_dir: str | None = None
    log_steps: int = 10

    @field_validator("log_dir")
    @classmethod
    def resolve_log_dir(cls, v: str | None) -> str | None:
        if v is not None:
            return str(Path(v).resolve())
        return v

    @field_validator("log_steps")
    @classmethod
    def validate_log_steps(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Log steps must be positive, got {v}.")
        return v


class LlamaCppConfig(BaseModel):
    """llama.cpp conversion and quantization settings."""

    model_config = ConfigDict(extra="forbid")

    convert: bool = False
    convert_type: str = "f16"
    quantize: bool = False
    quant_type: str = "q4_k_m"
    output_dir: str | None = None


class OllamaConfig(BaseModel):
    """Ollama integration settings."""

    model_config = ConfigDict(extra="forbid")

    create: bool = False
    model_name: str | None = None
    template: str | None = None


class EvaluationConfig(BaseModel):
    """Evaluation configuration for model benchmarking."""

    model_config = ConfigDict(extra="forbid")

    tasks: list[str] = Field(default_factory=list)
    num_fewshot: int = 0
    batch_size: int = 1
    limit: int | None = None

    @field_validator("num_fewshot")
    @classmethod
    def validate_num_fewshot(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"num_fewshot must be non-negative, got {v}.")
        return v

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Batch size must be positive, got {v}.")
        return v


class PublishingConfig(BaseModel):
    """HuggingFace Hub publishing configuration."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str | None = None
    private: bool = False
    commit_message: str = "Upload model via ForgeML"


class ExportConfig(BaseModel):
    """Model export configuration (e.g., ONNX)."""

    model_config = ConfigDict(extra="forbid")

    format: str = "onnx"
    opset_version: int = 17
    quantize: bool = False

    @field_validator("opset_version")
    @classmethod
    def validate_opset_version(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"ONNX opset version must be positive, got {v}.")
        return v


class AudioConfig(BaseModel):
    """Audio-specific configuration for ASR and audio classification tasks."""

    model_config = ConfigDict(extra="forbid")

    sample_rate: int = 16000
    max_duration: float = 30.0
    min_duration: float = 0.5
    language: str | None = None

    @field_validator("sample_rate")
    @classmethod
    def validate_sample_rate(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Sample rate must be positive, got {v}.")
        return v

    @field_validator("max_duration")
    @classmethod
    def validate_max_duration(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Max duration must be positive, got {v}.")
        return v

    @field_validator("min_duration")
    @classmethod
    def validate_min_duration(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Min duration must be non-negative, got {v}.")
        return v


class TabularConfig(BaseModel):
    """Tabular/classical-ML-specific configuration."""

    model_config = ConfigDict(extra="forbid")

    target_column: str = "target"
    feature_columns: list[str] | None = None
    categorical_columns: list[str] | None = None
    algorithm: str = "random_forest"
    cv_folds: int = 5
    problem_type: str = "classification"
    missing_strategy: str = "mean"

    @field_validator("cv_folds")
    @classmethod
    def validate_cv_folds(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"cv_folds must be positive, got {v}.")
        return v

    @field_validator("problem_type")
    @classmethod
    def validate_problem_type(cls, v: str) -> str:
        valid = ("classification", "regression", "timeseries")
        if v not in valid:
            raise ValueError(f"problem_type must be one of {valid}, got '{v}'.")
        return v

    @field_validator("missing_strategy")
    @classmethod
    def validate_missing_strategy(cls, v: str) -> str:
        valid = ("mean", "median", "mode", "drop")
        if v not in valid:
            raise ValueError(f"missing_strategy must be one of {valid}, got '{v}'.")
        return v


class MultimodalConfig(BaseModel):
    """Multimodal-specific configuration for VLM tasks."""

    model_config = ConfigDict(extra="forbid")

    image_size: int = 336
    max_image_tokens: int | None = None
    freeze_vision_tower: bool = True

    @field_validator("image_size")
    @classmethod
    def validate_image_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Image size must be positive, got {v}.")
        return v


class OptunaConfig(BaseModel):
    """Optuna hyperparameter search configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    n_trials: int = 20
    direction: str = "minimize"
    metric: str = "eval_loss"
    search_space: dict[str, Any] = Field(default_factory=dict)
    sampler: str = "tpe"
    pruner: str = "median"
    timeout: int | None = None

    @field_validator("n_trials")
    @classmethod
    def validate_n_trials(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"n_trials must be positive, got {v}.")
        return v

    @field_validator("direction")
    @classmethod
    def validate_direction(cls, v: str) -> str:
        valid = ("minimize", "maximize")
        if v not in valid:
            raise ValueError(f"direction must be one of {valid}, got '{v}'.")
        return v

    @field_validator("sampler")
    @classmethod
    def validate_sampler(cls, v: str) -> str:
        valid = ("tpe", "random", "grid")
        if v not in valid:
            raise ValueError(f"sampler must be one of {valid}, got '{v}'.")
        return v

    @field_validator("pruner")
    @classmethod
    def validate_pruner(cls, v: str) -> str:
        valid = ("median", "hyperband", "none")
        if v not in valid:
            raise ValueError(f"pruner must be one of {valid}, got '{v}'.")
        return v

    @field_validator("timeout")
    @classmethod
    def validate_timeout(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"timeout must be positive, got {v}.")
        return v


class AugmentationConfig(BaseModel):
    """Data augmentation configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    methods: list[str] = Field(default_factory=list)
    strength: float = 0.5
    probability: float = 0.5

    @field_validator("strength")
    @classmethod
    def validate_strength(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Augmentation strength must be between 0.0 and 1.0, got {v}.")
        return v

    @field_validator("probability")
    @classmethod
    def validate_probability(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Augmentation probability must be between 0.0 and 1.0, got {v}.")
        return v


def _get_registered_backend_names() -> set[str]:
    """Get valid backend names from the registry.

    Returns the set of registered backend names. If the registry cannot be
    imported (e.g. during early bootstrap), returns an empty set so that
    validation is effectively skipped (any backend name is accepted).
    """
    try:
        from forgeml.backends.registry import registered_backend_names

        names = registered_backend_names()
        if names:
            return names
    except Exception:
        pass
    return set()


class ForgeConfig(BaseModel):
    """Root configuration model for ForgeML."""

    model_config = ConfigDict(extra="forbid")

    task: TaskConfig
    backend: str = "auto"
    model: ModelConfig
    lora: LoRAConfig = LoRAConfig()
    training: TrainingConfig = TrainingConfig()
    dataset: DatasetConfig = DatasetConfig()
    output: OutputConfig = OutputConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    llamacpp: LlamaCppConfig = LlamaCppConfig()
    ollama: OllamaConfig = OllamaConfig()
    evaluation: EvaluationConfig | None = None
    publishing: PublishingConfig | None = None
    export: ExportConfig | None = None
    audio: AudioConfig | None = None
    multimodal: MultimodalConfig | None = None
    tabular: TabularConfig | None = None
    augmentation: AugmentationConfig | None = None
    optuna: OptunaConfig | None = None
    backend_config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v: str) -> str:
        if v == "auto":
            return v
        registered = _get_registered_backend_names()
        if registered and v not in registered:
            raise ValueError(
                f"Invalid backend '{v}'. Must be 'auto' or one of: {', '.join(sorted(registered))}"
            )
        return v
