"""Task-aware smart defaults for optional config sections.

Used by the interactive config editor to pre-populate sections
with sensible defaults based on the current task type.
"""

from __future__ import annotations

from typing import Any

# ── Suggestion tables keyed by (section, task_pattern) ────────────────────────
# Task patterns are matched in order; first match wins.
# "*" matches any suffix after the prefix (e.g. "text/*" matches "text/chat").
# A bare "*" is the catch-all default.

_SUGGESTIONS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "optuna": [
        ("text/ner", {
            "metric": "eval_f1",
            "direction": "maximize",
            "n_trials": 20,
            "sampler": "tpe",
            "pruner": "median",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-5, "high": 5e-4, "log": True},
                "epochs": {"type": "int", "low": 1, "high": 5},
                "weight_decay": {"type": "float", "low": 0.0, "high": 0.1},
                "warmup_steps": {"type": "int", "low": 0, "high": 200},
                "batch_size": {"type": "int", "low": 4, "high": 32},
            },
        }),
        ("text/qa", {
            "metric": "eval_f1",
            "direction": "maximize",
            "n_trials": 20,
            "sampler": "tpe",
            "pruner": "median",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-5, "high": 5e-4, "log": True},
                "epochs": {"type": "int", "low": 1, "high": 5},
                "weight_decay": {"type": "float", "low": 0.0, "high": 0.1},
                "warmup_steps": {"type": "int", "low": 0, "high": 200},
                "batch_size": {"type": "int", "low": 4, "high": 32},
            },
        }),
        ("audio/asr", {
            "metric": "eval_wer",
            "direction": "minimize",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
                "epochs": {"type": "int", "low": 3, "high": 20},
                "batch_size": {"type": "int", "low": 4, "high": 16},
            },
        }),
        ("vision/classification", {
            "metric": "eval_accuracy",
            "direction": "maximize",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
                "epochs": {"type": "int", "low": 5, "high": 50},
                "batch_size": {"type": "int", "low": 8, "high": 64},
            },
        }),
        ("tabular/classification", {
            "metric": "cv_f1_mean",
            "direction": "maximize",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
                "cv_folds": {"type": "int", "low": 3, "high": 10},
            },
        }),
        ("tabular/regression", {
            "metric": "cv_rmse_mean",
            "direction": "minimize",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
                "cv_folds": {"type": "int", "low": 3, "high": 10},
            },
        }),
        ("text/*", {
            "metric": "eval_loss",
            "direction": "minimize",
            "n_trials": 20,
            "sampler": "tpe",
            "pruner": "median",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-5, "high": 5e-4, "log": True},
                "epochs": {"type": "int", "low": 1, "high": 5},
                "weight_decay": {"type": "float", "low": 0.0, "high": 0.1},
                "warmup_steps": {"type": "int", "low": 0, "high": 200},
            },
        }),
        ("*", {
            "metric": "eval_loss",
            "direction": "minimize",
            "n_trials": 20,
            "sampler": "tpe",
            "pruner": "median",
            "search_space": {
                "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
                "epochs": {"type": "int", "low": 1, "high": 10},
            },
        }),
    ],
    "evaluation": [
        ("text/*", {
            "tasks": ["arc_challenge", "hellaswag"],
            "num_fewshot": 0,
            "batch_size": 1,
        }),
        ("audio/*", {
            "tasks": [],
            "batch_size": 8,
        }),
        ("tabular/*", {
            "tasks": [],
            "batch_size": 32,
        }),
    ],
    "augmentation": [
        ("vision/classification", {
            "enabled": True,
            "methods": ["random_flip", "color_jitter"],
            "strength": 0.5,
        }),
        ("vision/object_detection", {
            "enabled": True,
            "methods": ["random_flip"],
            "strength": 0.3,
        }),
        ("audio/*", {
            "enabled": True,
            "methods": ["time_stretch", "pitch_shift"],
            "strength": 0.3,
        }),
        ("text/*", {
            "enabled": True,
            "methods": ["synonym_replacement"],
            "strength": 0.3,
        }),
        ("*", {
            "enabled": True,
            "strength": 0.5,
        }),
    ],
    "export": [
        ("vision/*", {"format": "onnx", "opset_version": 17}),
        ("tabular/*", {"format": "onnx", "opset_version": 17}),
        ("text/*", {"format": "onnx", "opset_version": 17}),
    ],
    "publishing": [
        ("*", {
            "private": False,
            "commit_message": "Upload model via ForgeML",
        }),
    ],
    "llamacpp": [
        ("text/*", {
            "convert": True,
            "convert_type": "f16",
            "quantize": True,
            "quant_type": "q4_k_m",
        }),
    ],
    "ollama": [
        ("text/*", {"create": True}),
    ],
}


def _matches(pattern: str, task_type: str) -> bool:
    """Check if *task_type* matches a pattern like ``"text/*"`` or ``"*"``."""
    if pattern == "*":
        return True
    if pattern.endswith("/*"):
        return task_type.startswith(pattern[:-1])  # "text/" prefix
    return task_type == pattern


def get_section_suggestions(task_type: str, section: str) -> dict[str, Any]:
    """Return task-aware smart defaults for an optional config *section*.

    Args:
        task_type: Current task type string (e.g. ``"text/chat"``).
        section: Config section name (e.g. ``"optuna"``).

    Returns:
        A dict of suggested field values, or ``{}`` if no suggestions apply.
    """
    patterns = _SUGGESTIONS.get(section, [])
    for pattern, defaults in patterns:
        if _matches(pattern, task_type):
            # Return a copy so callers can mutate freely
            return dict(defaults)
    return {}
