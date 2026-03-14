"""Default configuration values per task type."""

from __future__ import annotations

from typing import Any

# Base defaults shared by all task types
_BASE_DEFAULTS: dict[str, Any] = {
    "lora": {
        "enabled": True,
        "rank": 16,
        "alpha": 32,
        "dropout": 0.0,
    },
    "training": {
        "epochs": 3,
        "batch_size": 4,
        "learning_rate": 2e-4,
        "max_seq_length": 2048,
        "gradient_accumulation_steps": 4,
        "warmup_steps": 10,
        "weight_decay": 0.01,
        "lr_scheduler": "cosine",
        "seed": 42,
    },
    "output": {
        "dir": "./output",
        "save_steps": 100,
        "save_total_limit": 3,
    },
    "monitoring": {
        "tensorboard": True,
        "log_steps": 10,
    },
}

# Per-task-type overrides on top of base defaults
_TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    "text/chat": {
        "dataset": {
            "format": "chatml",
        },
    },
    "text/instruction": {
        "dataset": {
            "format": "alpaca",
        },
    },
    "text/completion": {
        "dataset": {
            "format": "text",
        },
    },
    "text/dpo": {
        "dataset": {
            "format": "dpo",
        },
        "training": {
            "epochs": 1,
            "learning_rate": 5e-5,
        },
    },
    "text/code": {
        "dataset": {
            "format": "code_alpaca",
        },
        "training": {
            "max_seq_length": 8192,
        },
    },
    "text/rlhf": {
        "dataset": {
            "format": "dpo_pairs",
        },
        "training": {
            "epochs": 1,
            "learning_rate": 1e-5,
        },
    },
    "text/kto": {
        "dataset": {
            "format": "kto",
        },
        "training": {
            "epochs": 1,
            "learning_rate": 5e-5,
        },
    },
    "text/orpo": {
        "dataset": {
            "format": "dpo_pairs",
        },
        "training": {
            "epochs": 1,
            "learning_rate": 5e-5,
        },
    },
    "text/embedding": {
        "dataset": {
            "format": "triplet",
        },
        "training": {
            "epochs": 3,
            "batch_size": 32,
            "learning_rate": 2e-5,
            "max_seq_length": 512,
        },
        "lora": {
            "enabled": False,
        },
    },
    "text/retrieval": {
        "dataset": {
            "format": "triplet",
        },
        "training": {
            "epochs": 3,
            "batch_size": 32,
            "learning_rate": 2e-5,
            "max_seq_length": 512,
        },
        "lora": {
            "enabled": False,
        },
    },
    "text/ner": {
        "dataset": {
            "format": "conll",
        },
        "training": {
            "epochs": 5,
            "batch_size": 16,
            "learning_rate": 5e-5,
            "max_seq_length": 512,
        },
        "lora": {
            "enabled": False,
        },
    },
    "text/summarization": {
        "dataset": {
            "format": "article_summary",
        },
        "training": {
            "epochs": 3,
            "batch_size": 4,
            "learning_rate": 2e-5,
            "max_seq_length": 1024,
            "max_target_length": 256,
        },
    },
    "text/translation": {
        "dataset": {
            "format": "parallel_corpus",
        },
        "training": {
            "epochs": 3,
            "batch_size": 8,
            "learning_rate": 2e-5,
            "max_seq_length": 512,
            "max_target_length": 512,
        },
    },
    "text/qa": {
        "dataset": {
            "format": "squad",
        },
        "training": {
            "epochs": 3,
            "batch_size": 16,
            "learning_rate": 3e-5,
            "max_seq_length": 384,
        },
        "lora": {
            "enabled": False,
        },
    },
    "vision/classification": {
        "dataset": {
            "format": "image_folder",
        },
        "training": {
            "image_size": 224,
            "batch_size": 32,
            "epochs": 10,
            "learning_rate": 5e-5,
        },
        "lora": {
            "enabled": False,
        },
    },
    "vision/object_detection": {
        "dataset": {
            "format": "yolo",
        },
        "training": {
            "image_size": 640,
            "batch_size": 16,
            "epochs": 100,
            "learning_rate": 0.01,
        },
        "lora": {
            "enabled": False,
        },
    },
    "vision/generation": {
        "dataset": {
            "format": "image_folder",
        },
        "training": {
            "max_train_steps": 1000,
            "learning_rate": 1e-4,
            "batch_size": 1,
        },
        "lora": {
            "enabled": True,
            "rank": 4,
            "alpha": 4,
        },
    },
    "audio/asr": {
        "dataset": {
            "format": "common_voice",
        },
        "training": {
            "epochs": 3,
            "batch_size": 8,
            "learning_rate": 1e-5,
            "max_seq_length": 448,
            "gradient_accumulation_steps": 2,
            "warmup_steps": 500,
        },
        "lora": {
            "enabled": False,
        },
        "audio": {
            "sample_rate": 16000,
            "max_duration": 30.0,
            "min_duration": 0.5,
        },
    },
    "audio/classification": {
        "dataset": {
            "format": "audio_folder",
        },
        "training": {
            "epochs": 10,
            "batch_size": 16,
            "learning_rate": 3e-5,
            "gradient_accumulation_steps": 1,
        },
        "lora": {
            "enabled": False,
        },
        "audio": {
            "sample_rate": 16000,
            "max_duration": 10.0,
            "min_duration": 0.5,
        },
    },
    "tabular/classification": {
        "dataset": {
            "format": "csv",
        },
        "training": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.1,
        },
        "lora": {
            "enabled": False,
        },
        "tabular": {
            "algorithm": "random_forest",
            "problem_type": "classification",
            "cv_folds": 5,
            "missing_strategy": "mean",
        },
    },
    "tabular/regression": {
        "dataset": {
            "format": "csv",
        },
        "training": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.1,
        },
        "lora": {
            "enabled": False,
        },
        "tabular": {
            "algorithm": "random_forest",
            "problem_type": "regression",
            "cv_folds": 5,
            "missing_strategy": "mean",
        },
    },
    "tabular/timeseries": {
        "dataset": {
            "format": "csv",
        },
        "training": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.1,
        },
        "lora": {
            "enabled": False,
        },
        "tabular": {
            "algorithm": "prophet",
            "problem_type": "timeseries",
            "cv_folds": 5,
            "missing_strategy": "drop",
        },
    },
    "multimodal/vlm": {
        "dataset": {
            "format": "llava_json",
        },
        "training": {
            "epochs": 1,
            "batch_size": 1,
            "learning_rate": 2e-5,
            "max_seq_length": 2048,
            "gradient_accumulation_steps": 8,
            "warmup_steps": 100,
        },
        "lora": {
            "enabled": True,
            "rank": 16,
            "alpha": 32,
        },
        "multimodal": {
            "image_size": 336,
            "freeze_vision_tower": True,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into base dict.

    Args:
        base: Base dictionary (not modified).
        override: Override dictionary whose values take precedence.

    Returns:
        New merged dictionary.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def get_defaults(task_type_str: str) -> dict[str, Any]:
    """Get default configuration values for a task type.

    Args:
        task_type_str: Task type string (e.g., 'text/chat').

    Returns:
        Dictionary of default configuration values.
    """
    defaults = _BASE_DEFAULTS.copy()
    # Deep-copy nested dicts
    defaults = {k: (v.copy() if isinstance(v, dict) else v) for k, v in defaults.items()}
    for k, v in defaults.items():
        if isinstance(v, dict):
            defaults[k] = {kk: (vv.copy() if isinstance(vv, dict) else vv) for kk, vv in v.items()}

    task_overrides = _TASK_DEFAULTS.get(task_type_str, {})
    return _deep_merge(defaults, task_overrides)
