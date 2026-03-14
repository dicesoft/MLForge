"""forge config — interactive YAML config editor + schema/validate subcommands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from forgeml.cli import callbacks
from forgeml.cli.console import console, error, info, json_output, success, warning

# ---------------------------------------------------------------------------
# Typer sub-app — invoke_without_command=True preserves `forge config` as editor
# ---------------------------------------------------------------------------

config_app = typer.Typer(
    name="config",
    help="Manage ForgeML configuration.",
    no_args_is_help=False,
    invoke_without_command=True,
    rich_markup_mode="rich",
)

# ---------------------------------------------------------------------------
# Section-to-Pydantic-model mapping (for --section filtering in schema export)
# ---------------------------------------------------------------------------

_SECTION_TO_MODEL: dict[str, str] = {
    "task": "TaskConfig",
    "model": "ModelConfig",
    "training": "TrainingConfig",
    "dataset": "DatasetConfig",
    "lora": "LoRAConfig",
    "output": "OutputConfig",
    "monitoring": "MonitoringConfig",
    "audio": "AudioConfig",
    "tabular": "TabularConfig",
    "multimodal": "MultimodalConfig",
    "optuna": "OptunaConfig",
    "evaluation": "EvaluationConfig",
    "publishing": "PublishingConfig",
    "export": "ExportConfig",
    "augmentation": "AugmentationConfig",
    "llamacpp": "LlamaCppConfig",
    "ollama": "OllamaConfig",
}

# ---------------------------------------------------------------------------
# Sentinel: ESC pressed → return to parent menu
# ---------------------------------------------------------------------------

_ESCAPE_BACK = object()

# ---------------------------------------------------------------------------
# Field metadata — static choice lists for section/field combinations
# ---------------------------------------------------------------------------

_FIELD_CHOICES: dict[tuple[str, str], list[Any]] = {
    ("model", "quantization"): [None, "4bit", "8bit"],
    ("model", "dtype"): [None, "float16", "bfloat16", "float32"],
    ("training", "lr_scheduler"): ["cosine", "linear", "constant", "constant_with_warmup"],
    ("training", "method"): ["auto", "sft", "dpo", "ppo", "kto", "orpo"],
    ("training", "eval_strategy"): [None, "epoch", "steps"],
    ("tabular", "algorithm"): [
        "random_forest",
        "gradient_boosting",
        "svm",
        "xgboost",
        "lightgbm",
        "catboost",
        "prophet",
    ],
    ("tabular", "problem_type"): ["classification", "regression", "timeseries"],
    ("tabular", "missing_strategy"): ["mean", "median", "mode", "drop"],
    ("export", "format"): ["onnx", "coreml", "tflite"],
    ("optuna", "direction"): ["minimize", "maximize"],
    ("optuna", "sampler"): ["tpe", "random", "grid"],
    ("optuna", "pruner"): ["median", "hyperband", "none"],
    ("llamacpp", "convert_type"): ["f16", "bf16", "f32", "q8_0"],
    ("llamacpp", "quant_type"): [
        "q2_k",
        "q3_k_s",
        "q3_k_m",
        "q3_k_l",
        "q4_0",
        "q4_1",
        "q4_k_s",
        "q4_k_m",
        "q5_0",
        "q5_1",
        "q5_k_s",
        "q5_k_m",
        "q6_k",
        "q8_0",
        "q8_k",
        "f16",
        "bf16",
        "f32",
    ],
    ("training", "mixed_precision"): [None, "fp16", "bf16"],
    ("dataset", "split"): ["train", "test", "validation"],
    ("dataset", "format"): [None, "chatml", "alpaca", "text", "sharegpt", "instruction"],
    ("optuna", "metric"): [
        "eval_loss",
        "eval_accuracy",
        "eval_f1",
        "val_accuracy",
        "val_r2",
        "val_f1",
        "train_accuracy",
        "train_r2",
        "cv_accuracy_mean",
        "cv_r2_mean",
        "accuracy",
        "f1",
        "rmse",
        "(custom)",
    ],
}

# Common lm-eval-harness benchmark presets
# Common searchable hyperparameters for Optuna search_space editor
_SEARCH_SPACE_PARAMS: list[str] = [
    "learning_rate",
    "epochs",
    "batch_size",
    "weight_decay",
    "warmup_steps",
    "gradient_accumulation_steps",
    "lr_scheduler",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "max_seq_length",
    "cv_folds",
    "(custom)",
]

# Common lm-eval-harness benchmark presets
_EVAL_TASK_PRESETS: list[str] = [
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "mmlu",
    "winogrande",
    "truthfulqa_mc2",
    "gsm8k",
    "boolq",
    "piqa",
    "openbookqa",
]

# Section display labels and their field schemas (field_name, type, description)
_SECTION_FIELDS: dict[str, list[tuple[str, type, str]]] = {
    "task": [
        ("type", str, "Task type (e.g. text/chat, vision/classification)"),
    ],
    "model": [
        ("name", str, "Model name or HuggingFace path"),
        ("quantization", str, "Quantization mode"),
        ("dtype", str, "Data type"),
        ("trust_remote_code", bool, "Trust remote code from HuggingFace"),
        ("max_seq_length", int, "Max sequence length"),
        ("reward_model", str, "Reward model (for RLHF)"),
        ("num_labels", int, "Number of labels (for NER/classification)"),
        ("classifier_dropout", float, "Classifier dropout rate"),
        ("vae", str, "VAE model for vision generation"),
        ("freeze_vision", bool, "Freeze vision encoder weights"),
    ],
    "lora": [
        ("enabled", bool, "Enable LoRA adapters"),
        ("rank", int, "LoRA rank"),
        ("alpha", int, "LoRA alpha"),
        ("target_modules", list, "Target modules (comma-separated)"),
        ("dropout", float, "LoRA dropout"),
    ],
    "training": [
        ("method", str, "Training method"),
        ("epochs", int, "Number of epochs"),
        ("batch_size", int, "Batch size"),
        ("learning_rate", float, "Learning rate"),
        ("max_seq_length", int, "Max sequence length"),
        ("gradient_accumulation_steps", int, "Gradient accumulation steps"),
        ("warmup_steps", int, "Warmup steps"),
        ("weight_decay", float, "Weight decay"),
        ("lr_scheduler", str, "Learning rate scheduler"),
        ("fp16", bool, "Use FP16 mixed precision"),
        ("bf16", bool, "Use BF16 mixed precision"),
        ("seed", int, "Random seed"),
        ("eval_strategy", str, "Evaluation strategy"),
        ("eval_steps", int, "Evaluation steps interval"),
        ("beta", float, "Beta parameter (DPO/KTO/ORPO)"),
        ("max_train_steps", int, "Max training steps (PPO)"),
        ("early_stopping_patience", int, "Early stopping patience (epochs)"),
        ("early_stopping_metric", str, "Metric for early stopping"),
        ("mixed_precision", str, "Mixed precision mode"),
        ("image_size", int, "Image size for vision tasks"),
        ("max_target_length", int, "Max target length (summarization/translation/QA)"),
    ],
    "dataset": [
        ("name", str, "HuggingFace dataset name"),
        ("path", str, "Local dataset path"),
        ("subset", str, "Dataset subset/config"),
        ("format", str, "Dataset format"),
        ("split", str, "Dataset split"),
        ("max_samples", int, "Max number of samples"),
        ("streaming", bool, "Use streaming mode"),
        ("val_split", float, "Validation split fraction"),
        ("min_per_class", int, "Min samples per class for balancing"),
        ("trust_remote_code", bool, "Trust dataset remote code"),
        ("num_classes", int, "Limit number of classes"),
        ("test_split", float, "Test split fraction"),
    ],
    "output": [
        ("dir", str, "Output directory"),
        ("save_steps", int, "Save checkpoint every N steps"),
        ("save_total_limit", int, "Max saved checkpoints"),
        ("push_to_hub", bool, "Push to HuggingFace Hub"),
    ],
    "monitoring": [
        ("tensorboard", bool, "Enable TensorBoard logging"),
        ("log_dir", str, "TensorBoard log directory"),
        ("log_steps", int, "Log every N steps"),
    ],
    "audio": [
        ("sample_rate", int, "Audio sample rate (Hz)"),
        ("max_duration", float, "Max audio duration (seconds)"),
        ("min_duration", float, "Min audio duration (seconds)"),
        ("language", str, "Language code (e.g. en, ar)"),
    ],
    "tabular": [
        ("target_column", str, "Target/label column name"),
        ("feature_columns", list, "Feature columns (comma-separated)"),
        ("categorical_columns", list, "Categorical columns (comma-separated)"),
        ("algorithm", str, "ML algorithm"),
        ("cv_folds", int, "Cross-validation folds"),
        ("problem_type", str, "Problem type"),
        ("missing_strategy", str, "Missing value strategy"),
    ],
    "multimodal": [
        ("image_size", int, "Image size (pixels)"),
        ("max_image_tokens", int, "Max image tokens"),
        ("freeze_vision_tower", bool, "Freeze vision tower weights"),
    ],
    "evaluation": [
        ("tasks", list, "Evaluation tasks (comma-separated)"),
        ("num_fewshot", int, "Number of few-shot examples"),
        ("batch_size", int, "Evaluation batch size"),
        ("limit", int, "Limit number of examples"),
    ],
    "publishing": [
        ("repo_id", str, "HuggingFace repo ID"),
        ("private", bool, "Make repo private"),
        ("commit_message", str, "Commit message"),
    ],
    "export": [
        ("format", str, "Export format"),
        ("opset_version", int, "ONNX opset version"),
        ("quantize", bool, "Quantize exported model"),
    ],
    "augmentation": [
        ("enabled", bool, "Enable data augmentation"),
        ("methods", list, "Augmentation methods (comma-separated)"),
        ("strength", float, "Augmentation strength (0.0-1.0)"),
        ("probability", float, "Augmentation probability (0.0-1.0)"),
    ],
    "optuna": [
        ("n_trials", int, "Number of Optuna trials"),
        ("direction", str, "Optimization direction"),
        ("metric", str, "Optimization metric"),
        ("sampler", str, "Search sampler"),
        ("pruner", str, "Trial pruner"),
        ("timeout", int, "Timeout in seconds"),
        ("search_space", dict, "Hyperparameter search space"),
    ],
    "llamacpp": [
        ("convert", bool, "Convert model to GGUF"),
        ("convert_type", str, "Conversion type (e.g. f16)"),
        ("quantize", bool, "Quantize GGUF model"),
        ("quant_type", str, "Quantization type (e.g. q4_k_m)"),
        ("output_dir", str, "GGUF output directory"),
    ],
    "ollama": [
        ("create", bool, "Create Ollama model"),
        ("model_name", str, "Ollama model name"),
        ("template", str, "Ollama Modelfile template"),
    ],
}

# Core sections always shown
_CORE_SECTIONS = ("task", "model", "training", "dataset", "output", "monitoring")

# Sections only shown for specific modalities
_MODALITY_SECTIONS: dict[str, list[str]] = {
    "text/": ["lora"],
    "vision/generation": ["lora"],
    "multimodal/": ["lora", "multimodal"],
    "audio/": ["audio"],
    "tabular/": ["tabular"],
}

# Optional sections shown as "+ Add ..." entries
_OPTIONAL_SECTIONS = (
    "evaluation",
    "publishing",
    "export",
    "augmentation",
    "optuna",
    "llamacpp",
    "ollama",
)


# ---------------------------------------------------------------------------
# Summary display
# ---------------------------------------------------------------------------


def _show_summary(data: dict[str, Any]) -> None:
    """Show a Rich Panel summarizing the current config state.

    Args:
        data: The raw config dictionary.
    """
    from rich.panel import Panel
    from rich.table import Table

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="bold cyan", min_width=12)
    table.add_column("Value")

    # Task
    task_data = data.get("task", {})
    task_type = task_data.get("type", "?") if isinstance(task_data, dict) else str(task_data)
    table.add_row("Task", task_type)

    # Model
    model_data = data.get("model", {})
    model_name = model_data.get("name", "?") if isinstance(model_data, dict) else str(model_data)
    table.add_row("Model", model_name)

    # Backend
    table.add_row("Backend", str(data.get("backend", "auto")))

    # Dataset
    ds = data.get("dataset", {})
    if isinstance(ds, dict):
        ds_display = ds.get("name") or ds.get("path") or "?"
    else:
        ds_display = str(ds)
    table.add_row("Dataset", ds_display)

    # Training params
    tr = data.get("training", {})
    if isinstance(tr, dict):
        epochs = tr.get("epochs", "?")
        batch = tr.get("batch_size", "?")
        lr = tr.get("learning_rate", "?")
        table.add_row("Epochs", str(epochs))
        table.add_row("Batch size", str(batch))
        table.add_row("Learning rate", str(lr))

    # LoRA
    lora = data.get("lora", {})
    if isinstance(lora, dict) and lora.get("enabled", True):
        rank = lora.get("rank", "?")
        table.add_row("LoRA rank", str(rank))

    panel = Panel(table, title="[bold]Config Summary[/bold]", border_style="blue", expand=False)
    console.print()
    console.print(panel)
    console.print()


# ---------------------------------------------------------------------------
# Section menu builder
# ---------------------------------------------------------------------------


def _get_task_type(data: dict[str, Any]) -> str:
    """Extract the task type string from config data."""
    task_data = data.get("task", {})
    if isinstance(task_data, dict):
        return task_data.get("type", "")
    return str(task_data)


def _build_section_menu(data: dict[str, Any], task_type: str) -> list[tuple[str | None, str]]:
    """Build the section menu with (key, display_label) pairs.

    Args:
        data: The raw config dictionary.
        task_type: The task type string (e.g. ``text/chat``).

    Returns:
        List of ``(section_key, display_label)`` tuples.
        ``section_key`` is ``None`` for action entries (save/discard).
    """
    items: list[tuple[str | None, str]] = []

    # Core sections
    for section in _CORE_SECTIONS:
        value_preview = _section_preview(data, section)
        items.append((section, f"  {section:<14} {value_preview}"))

    # Backend (always)
    items.append(("backend", f"  {'backend':<14} = {data.get('backend', 'auto')}"))

    # Modality-specific sections
    modality_keys: list[str] = []
    for prefix, sections in _MODALITY_SECTIONS.items():
        if task_type.startswith(prefix):
            modality_keys.extend(sections)

    # Deduplicate while preserving order
    seen: set[str] = set()
    for key in modality_keys:
        if key not in seen:
            seen.add(key)
            if key in data:
                value_preview = _section_preview(data, key)
                items.append((key, f"  {key:<14} {value_preview}"))
                items.append((f"__remove__{key}", f"  [red]- Remove {key}[/red]"))
            else:
                items.append((key, f"  + Add {key}"))

    # Optional sections
    for section in _OPTIONAL_SECTIONS:
        if section in seen:
            continue
        if section in data and data[section] is not None:
            value_preview = _section_preview(data, section)
            items.append((section, f"  {section:<14} {value_preview}"))
            items.append((f"__remove__{section}", f"  [red]- Remove {section}[/red]"))
        else:
            items.append((section, f"  + Add {section}"))

    # Actions
    items.append(("__save__", "  [green]Save and exit[/green]"))
    items.append(("__discard__", "  [red]Discard and exit[/red]"))

    return items


def _section_preview(data: dict[str, Any], section: str) -> str:
    """Build a short preview string for a section.

    Args:
        data: The raw config dictionary.
        section: Section key name.

    Returns:
        A compact ``= value`` or ``(N fields set)`` string.
    """
    sec_data = data.get(section, {})
    if not isinstance(sec_data, dict):
        return f"= {sec_data}"

    # For small sections, show key values
    if section == "task":
        return f"= {sec_data.get('type', '?')}"
    if section == "model":
        return f"= {sec_data.get('name', '?')}"
    if section == "dataset":
        return f"= {sec_data.get('name') or sec_data.get('path') or '?'}"
    if section == "output":
        return f"= {sec_data.get('dir', '?')}"

    non_none = sum(1 for v in sec_data.values() if v is not None)
    return f"({non_none} field{'s' if non_none != 1 else ''} set)"


# ---------------------------------------------------------------------------
# Field editing
# ---------------------------------------------------------------------------


def _edit_field(
    name: str,
    current_value: Any,
    field_meta: tuple[str, type, str],
    section: str,
) -> Any:
    """Edit a single field with type-appropriate prompting.

    Args:
        name: The field name.
        current_value: The current value (may be ``None``).
        field_meta: Tuple of ``(field_name, field_type, description)``.
        section: The parent section key.

    Returns:
        The new value, or the unchanged current value if skipped.
    """
    _, field_type, description = field_meta

    # Special case: evaluation tasks use preset picker
    if section == "evaluation" and name == "tasks":
        return _edit_eval_tasks_field(current_value)

    # Special case: optuna search_space uses sub-editor
    if section == "optuna" and name == "search_space":
        return _edit_search_space(current_value)

    # Check for explicit choice lists
    choices = _FIELD_CHOICES.get((section, name))

    # Special case: task type uses VALID_TEMPLATES
    if section == "task" and name == "type":
        from forgeml.cli.init_cmd import VALID_TEMPLATES

        choices = list(VALID_TEMPLATES)

    if choices is not None:
        return _edit_choice_field(name, current_value, choices, description)

    if field_type is bool:
        return _edit_bool_field(name, current_value, description)

    if field_type is int:
        return _edit_numeric_field(name, current_value, description, int)

    if field_type is float:
        return _edit_numeric_field(name, current_value, description, float)

    if field_type is list:
        return _edit_list_field(name, current_value, description)

    # Default: string prompt
    return _edit_str_field(name, current_value, description)


def _edit_choice_field(
    name: str,
    current_value: Any,
    choices: list[Any],
    description: str,
) -> Any:
    """Edit a field with a fixed set of choices using beaupy.select().

    Args:
        name: Field name.
        current_value: Current value.
        choices: List of valid choices.
        description: Field description.

    Returns:
        The selected choice value, or ``_ESCAPE_BACK`` if ESC was pressed.
    """
    import beaupy

    display_choices = []
    for c in choices:
        label = str(c) if c is not None else "(none)"
        if c == current_value:
            label += "  (current)"
        display_choices.append(label)

    # Find current index for cursor start
    cursor_index = 0
    for i, c in enumerate(choices):
        if c == current_value:
            cursor_index = i
            break

    console.print(f"\n[bold]{name}[/bold] - {description}  [dim](ESC to go back)[/dim]")
    if current_value is not None:
        console.print(f"  Current: [cyan]{current_value}[/cyan]")

    selected = beaupy.select(
        display_choices,
        cursor_style="cyan",
        cursor_index=cursor_index,
        return_index=True,
    )

    if selected is None:
        return _ESCAPE_BACK

    value = choices[selected]
    if value == "(custom)":
        custom_val: str = typer.prompt("  Enter custom value", default="")
        return custom_val if custom_val else _ESCAPE_BACK
    return value


def _edit_bool_field(name: str, current_value: Any, description: str) -> bool:
    """Edit a boolean field using typer.confirm().

    Args:
        name: Field name.
        current_value: Current boolean value.
        description: Field description.

    Returns:
        The new boolean value.
    """
    default = current_value if isinstance(current_value, bool) else False
    console.print(f"\n[bold]{name}[/bold] - {description}")
    return typer.confirm(f"  Enable {name}?", default=default)


def _edit_numeric_field(
    name: str,
    current_value: Any,
    description: str,
    num_type: type,
) -> int | float | None:
    """Edit an int or float field using typer.prompt().

    Args:
        name: Field name.
        current_value: Current numeric value.
        description: Field description.
        num_type: Either ``int`` or ``float``.

    Returns:
        The new numeric value, or ``None`` if the user enters empty for an optional field.
    """
    console.print(f"\n[bold]{name}[/bold] - {description}")
    default = current_value if current_value is not None else ""

    if current_value is None:
        # Optional field — allow empty to skip
        console.print("  (press Enter to leave unset)")
        raw = typer.prompt(f"  {name}", default="", show_default=False)
        if raw == "":
            return None
        try:
            return num_type(raw)
        except (ValueError, TypeError):
            warning(f"Invalid {num_type.__name__}, keeping unset")
            return None

    console.print("  [dim](Enter to keep current)[/dim]")
    return typer.prompt(f"  {name}", default=default, type=num_type)


def _edit_str_field(name: str, current_value: Any, description: str) -> str | None:
    """Edit a string field using typer.prompt().

    Args:
        name: Field name.
        current_value: Current string value.
        description: Field description.

    Returns:
        The new string value, or ``None`` if cleared.
    """
    console.print(f"\n[bold]{name}[/bold] - {description}")

    if current_value is None:
        console.print("  (press Enter to leave unset)")
        raw = typer.prompt(f"  {name}", default="", show_default=False)
        return raw if raw != "" else None

    console.print("  [dim](Enter to keep current)[/dim]")
    result: str = typer.prompt(f"  {name}", default=current_value)
    return result


def _edit_list_field(name: str, current_value: Any, description: str) -> list[str] | None:
    """Edit a list[str] field by showing current items and offering add/remove.

    Args:
        name: Field name.
        current_value: Current list value (or ``None``).
        description: Field description.

    Returns:
        The updated list, or ``None`` if empty.
    """
    import beaupy

    items: list[str] = list(current_value) if isinstance(current_value, list) else []

    console.print(f"\n[bold]{name}[/bold] - {description}  [dim](ESC to go back)[/dim]")
    if items:
        console.print(f"  Current: {', '.join(str(i) for i in items)}")
    else:
        console.print("  Current: (empty)")

    actions = ["Keep current", "Replace (comma-separated)", "Clear"]
    selected = beaupy.select(actions, cursor_style="cyan", return_index=True)

    if selected is None:
        return _ESCAPE_BACK
    if selected == 0:
        return items if items else None

    if selected == 2:
        return None

    # Replace
    raw = typer.prompt("  Enter items (comma-separated)", default="")
    if not raw.strip():
        return None

    new_items = [item.strip() for item in raw.split(",") if item.strip()]
    return new_items if new_items else None


# ---------------------------------------------------------------------------
# Section editing
# ---------------------------------------------------------------------------


def _format_field_value(value: Any, max_len: int = 30) -> str:
    """Format a field value for compact display in the field picker.

    Args:
        value: The field value to format.
        max_len: Maximum display length before truncation.

    Returns:
        Compact display string.
    """
    if value is None:
        return "(not set)"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        joined = ", ".join(str(item) for item in value)
        if len(joined) > max_len:
            return joined[: max_len - 3] + "..."
        return joined
    text = str(value)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _edit_eval_tasks_field(
    current_value: Any,
) -> list[str] | None | object:
    """Edit evaluation tasks using preset multi-select.

    Args:
        current_value: Current list of tasks.

    Returns:
        Updated task list, None if cleared, or _ESCAPE_BACK.
    """
    import beaupy

    items: list[str] = list(current_value) if isinstance(current_value, list) else []

    console.print("\n[bold]tasks[/bold] — Evaluation benchmarks  [dim](ESC to go back)[/dim]")
    if items:
        console.print(f"  Current: {', '.join(items)}")

    options = ["Pick from presets", "Enter manually (comma-separated)", "Clear"]
    selected = beaupy.select(options, cursor_style="cyan", return_index=True)

    if selected is None:
        return _ESCAPE_BACK

    if selected == 2:
        return None

    if selected == 1:
        raw = typer.prompt("  Enter tasks (comma-separated)", default="")
        if not raw.strip():
            return items if items else None
        return [t.strip() for t in raw.split(",") if t.strip()]

    # Preset picker with multi-select
    # Mark currently selected tasks
    preset_labels = []
    ticked = []
    for i, task in enumerate(_EVAL_TASK_PRESETS):
        label = task
        if task in items:
            label += "  (current)"
            ticked.append(i)
        preset_labels.append(label)

    console.print("\n  [dim]Space to toggle, Enter to confirm[/dim]")
    selected_indices = beaupy.select_multiple(
        preset_labels,
        cursor_style="cyan",
        tick_style="green",
        ticked_indices=ticked,
        return_indices=True,
    )

    if selected_indices is None:
        return items if items else None

    picked = [_EVAL_TASK_PRESETS[i] for i in selected_indices]
    # Merge with any custom tasks not in presets
    custom = [t for t in items if t not in _EVAL_TASK_PRESETS]
    result = picked + custom
    return result if result else None


def _edit_search_space(
    current_value: Any,
) -> dict[str, Any] | None | object:
    """Edit Optuna search_space using an interactive sub-editor.

    Args:
        current_value: Current search_space dict (or ``None``).

    Returns:
        Updated search_space dict, None if cleared, or _ESCAPE_BACK.
    """
    import beaupy

    space: dict[str, Any] = dict(current_value) if isinstance(current_value, dict) else {}

    console.print(
        "\n[bold]search_space[/bold] — Hyperparameter search space  [dim](ESC to go back)[/dim]"
    )

    while True:
        # Show current entries
        if space:
            console.print()
            for param_name, spec in space.items():
                if isinstance(spec, dict):
                    ptype = spec.get("type", "?")
                    if ptype == "categorical":
                        detail = f"categorical: {spec.get('choices', [])}"
                    else:
                        detail = f"{ptype}: [{spec.get('low', '?')}, {spec.get('high', '?')}]" + (
                            " log" if spec.get("log") else ""
                        )
                else:
                    detail = str(spec)
                console.print(f"  [cyan]{param_name}[/cyan] → {detail}")
        else:
            console.print("  (no parameters defined)")

        actions = ["Add parameter", "Remove parameter", "Done"]
        if not space:
            actions = ["Add parameter", "Done"]

        selected = beaupy.select(actions, cursor_style="cyan", return_index=True)
        if selected is None:
            return _ESCAPE_BACK

        action = actions[selected]

        if action == "Done":
            return space if space else None

        if action == "Remove parameter":
            param_names = list(space.keys())
            console.print("\n  [bold]Remove which parameter?[/bold]")
            rm_idx = beaupy.select(param_names, cursor_style="cyan", return_index=True)
            if rm_idx is not None:
                removed = param_names[rm_idx]
                del space[removed]
                info(f"  Removed '{removed}'")
            continue

        # --- Add parameter ---
        console.print("\n  [bold]Parameter name:[/bold]")
        name_idx = beaupy.select(_SEARCH_SPACE_PARAMS, cursor_style="cyan", return_index=True)
        if name_idx is None:
            continue

        param_name = _SEARCH_SPACE_PARAMS[name_idx]
        if param_name == "(custom)":
            param_name = typer.prompt("    Custom parameter name", default="")
            if not param_name.strip():
                continue
            param_name = param_name.strip()

        # Pick type
        console.print(f"\n  [bold]Type for '{param_name}':[/bold]")
        type_choices = ["float", "int", "categorical"]
        type_idx = beaupy.select(type_choices, cursor_style="cyan", return_index=True)
        if type_idx is None:
            continue
        param_type = type_choices[type_idx]

        if param_type == "categorical":
            raw = typer.prompt("    Choices (comma-separated)", default="")
            if not raw.strip():
                continue
            choices = [c.strip() for c in raw.split(",") if c.strip()]
            if not choices:
                continue
            space[param_name] = {"type": "categorical", "choices": choices}
            success(f"  Added '{param_name}' = categorical({choices})")
        else:
            # float or int
            num_type = float if param_type == "float" else int
            try:
                low = num_type(typer.prompt(f"    Low ({param_type})", default=""))
                high = num_type(typer.prompt(f"    High ({param_type})", default=""))
            except (ValueError, TypeError):
                warning("    Invalid numeric input, skipping")
                continue
            if low >= high:
                warning("    Low must be less than high, skipping")
                continue
            use_log = typer.confirm("    Log scale?", default=False)
            spec: dict[str, Any] = {"type": param_type, "low": low, "high": high}
            if use_log:
                spec["log"] = True
            space[param_name] = spec
            log_str = " (log)" if use_log else ""
            success(f"  Added '{param_name}' = {param_type}[{low}, {high}]{log_str}")

    return space if space else None


def _edit_section(data: dict[str, Any], section: str, task_type: str) -> dict[str, Any]:
    """Edit fields in a section via a pick-a-field menu.

    Args:
        data: The full config dictionary (mutated in-place).
        section: The section key to edit.
        task_type: The current task type string.

    Returns:
        The updated config dictionary.
    """
    import beaupy

    # Special case: backend is a top-level string, not a dict section
    if section == "backend":
        return _edit_backend(data)

    # Get or create the section dict — offer smart defaults for new sections
    if section not in data or data[section] is None:
        from forgeml.config.suggestions import get_section_suggestions

        suggestions = get_section_suggestions(task_type, section)
        if suggestions:
            console.print(f"\n  [dim]Suggested defaults for {section} ({task_type}):[/dim]")
            for k, v in suggestions.items():
                console.print(f"    [cyan]{k}[/cyan] = {v}")
            if typer.confirm("  Apply suggested defaults?", default=True):
                data[section] = suggestions
            else:
                data[section] = {}
        else:
            data[section] = {}

    sec_data = data[section]
    if not isinstance(sec_data, dict):
        sec_data = {}
        data[section] = sec_data

    fields = _SECTION_FIELDS.get(section, [])
    if not fields:
        warning(f"No editable fields defined for section '{section}'")
        return data

    console.print(f"\n[bold blue]--- Editing: {section} ---[/bold blue]")
    console.print("[dim]  Pick a field to edit (ESC or 'Done' to return)[/dim]")

    while True:
        # Build field picker menu
        menu_items: list[str] = []
        for field_meta in fields:
            fname = field_meta[0]
            current_value = sec_data.get(fname)
            display_val = _format_field_value(current_value)
            menu_items.append(f"  {fname:<28} = {display_val}")

        # "Remove a field" option (only if section has set fields)
        set_fields = [f[0] for f in fields if sec_data.get(f[0]) is not None]
        has_remove = bool(set_fields)
        if has_remove:
            menu_items.append("  [red]Remove a field[/red]")

        menu_items.append("  [green]Done — return to main menu[/green]")

        selected = beaupy.select(menu_items, cursor_style="cyan", return_index=True)

        # ESC pressed
        if selected is None:
            break

        # "Done" is always the last item
        done_index = len(menu_items) - 1
        remove_index = len(fields) if has_remove else None

        if selected == done_index:
            break

        # Handle "Remove a field"
        if has_remove and selected == remove_index:
            console.print("\n  [bold]Remove which field?[/bold]")
            rm_idx = beaupy.select(set_fields, cursor_style="cyan", return_index=True)
            if rm_idx is not None:
                removed_field = set_fields[rm_idx]
                sec_data.pop(removed_field, None)
                info(f"  Removed '{removed_field}'")
            continue

        # Edit the selected field
        field_meta = fields[selected]
        fname = field_meta[0]
        current_value = sec_data.get(fname)
        new_value = _edit_field(fname, current_value, field_meta, section)

        if new_value is _ESCAPE_BACK:
            continue  # Back to field picker, not main menu

        if new_value is not None:
            sec_data[fname] = new_value
        elif fname in sec_data and new_value is None:
            sec_data[fname] = None

    # Clean up None values from the section dict
    sec_data = {k: v for k, v in sec_data.items() if v is not None}
    if sec_data:
        data[section] = sec_data
    else:
        # Remove empty optional sections entirely
        if section in _OPTIONAL_SECTIONS:
            data.pop(section, None)

    return data


def _edit_backend(data: dict[str, Any]) -> dict[str, Any]:
    """Edit the top-level backend string field.

    Args:
        data: The full config dictionary.

    Returns:
        The updated config dictionary.
    """
    import beaupy

    current = data.get("backend", "auto")
    options = ["auto", "trl", "unsloth", "torchtune", "axolotl", "(other)"]

    console.print("\n[bold blue]--- Editing: backend ---[/bold blue]")
    console.print(f"  Current: [cyan]{current}[/cyan]")

    selected = beaupy.select(options, cursor_style="cyan", return_index=True)
    if selected is None:
        return data

    if options[selected] == "(other)":
        custom: str = typer.prompt("  Backend name", default=current)
        data["backend"] = custom
    else:
        data["backend"] = options[selected]

    return data


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_config(data: dict[str, Any]) -> list[str]:
    """Validate config data against the ForgeConfig Pydantic model.

    Args:
        data: The raw config dictionary.

    Returns:
        List of validation error messages. Empty list means valid.
    """
    from forgeml.config.models import ForgeConfig

    errors: list[str] = []
    try:
        ForgeConfig.model_validate(data)
    except Exception as exc:
        # Pydantic ValidationError has .errors() but catch broadly
        err_msg = str(exc)
        # Try to extract individual error messages
        if hasattr(exc, "errors"):
            for err in exc.errors():  # type: ignore[union-attr]
                loc = " -> ".join(str(part) for part in err.get("loc", []))
                msg = err.get("msg", "Unknown error")
                errors.append(f"{loc}: {msg}")
        else:
            errors.append(err_msg)
    return errors


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def _save_config(data: dict[str, Any], path: Path) -> None:
    """Save config data to a YAML file.

    Args:
        data: The config dictionary to save.
        path: The file path to write.
    """
    import yaml

    # Clean up None values at the top level
    clean: dict[str, Any] = {}
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, dict):
            # Remove None-valued keys inside sections
            cleaned_section = {sk: sv for sk, sv in v.items() if sv is not None}
            if cleaned_section:
                clean[k] = cleaned_section
        else:
            clean[k] = v

    content = yaml.dump(clean, default_flow_style=False, sort_keys=False, allow_unicode=True)
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main command
# ---------------------------------------------------------------------------


@config_app.callback(invoke_without_command=True)
def config_main(
    ctx: typer.Context,
    config: str = typer.Option(
        "forge.yaml",
        "--config",
        "-c",
        help="Path to the forge.yaml config file.",
    ),
    section: str | None = typer.Option(  # noqa: UP007
        None,
        "--section",
        "-s",
        help="Jump directly to a section (e.g., training, model).",
    ),
) -> None:
    """Interactively edit a ForgeML config file.

    Loads the YAML config, shows a summary, and presents a section-based
    menu for editing fields with type-appropriate prompts.
    """
    # If a subcommand was invoked (schema, validate), skip the editor
    if ctx.invoked_subcommand is not None:
        return

    # Guard: config editing is fully interactive and cannot run in non-interactive mode
    if callbacks.non_interactive:
        error(
            "The 'config' command requires interactive mode. "
            "Use '--set key=value' on train/eval commands to override config values "
            "programmatically, or edit the YAML file directly."
        )
        raise typer.Exit(code=2)

    import yaml

    config_path = Path(config).resolve()

    if not config_path.exists():
        error(f"Config file not found: {config_path}")
        info("Run 'forge init <project>' to create a new project with a config file.")
        raise typer.Exit(code=2)

    # Load config
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data: dict[str, Any] = yaml.safe_load(raw_text) or {}
    except yaml.YAMLError as exc:
        error(f"Failed to parse YAML: {exc}")
        raise typer.Exit(code=2)

    if not isinstance(data, dict):
        error("Config file does not contain a YAML mapping at the top level.")
        raise typer.Exit(code=2)

    task_type = _get_task_type(data)

    # Direct section jump
    if section is not None:
        if section not in _SECTION_FIELDS and section != "backend":
            error(
                f"Unknown section: '{section}'. "
                f"Valid sections: {', '.join(list(_SECTION_FIELDS.keys()) + ['backend'])}"
            )
            raise typer.Exit(code=2)

        _show_summary(data)
        data = _edit_section(data, section, task_type)

        # Validate and save
        errors = _validate_config(data)
        if errors:
            warning("Validation errors:")
            for err_msg in errors:
                console.print(f"  [red]-[/red] {err_msg}")
            if not typer.confirm("\nSave anyway?", default=False):
                info("Discarded changes.")
                raise typer.Exit(code=0)

        _save_config(data, config_path)
        success(f"Config saved to {config_path}")
        return

    # Interactive menu loop
    import beaupy

    while True:
        _show_summary(data)

        # Rebuild task_type in case it changed
        task_type = _get_task_type(data)

        menu_items = _build_section_menu(data, task_type)
        display_options = [label for _, label in menu_items]

        console.print("[bold]Select a section to edit:[/bold]")
        selected = beaupy.select(display_options, cursor_style="cyan", return_index=True)

        if selected is None:
            if typer.confirm("Discard all changes?", default=False):
                info("Changes discarded.")
                raise typer.Exit(code=0)
            continue

        section_key = menu_items[selected][0]

        # Handle actions
        if section_key == "__save__":
            errors = _validate_config(data)
            if errors:
                warning("Validation errors found:")
                for err_msg in errors:
                    console.print(f"  [red]-[/red] {err_msg}")
                if not typer.confirm("\nSave anyway?", default=False):
                    continue
            _save_config(data, config_path)
            success(f"Config saved to {config_path}")
            return

        if section_key == "__discard__":
            if typer.confirm("Discard all changes?", default=False):
                info("Changes discarded.")
                raise typer.Exit(code=0)
            continue

        if section_key is None:
            continue

        # Handle remove-section entries
        if isinstance(section_key, str) and section_key.startswith("__remove__"):
            rm_section = section_key[len("__remove__") :]
            if typer.confirm(f"Remove section '{rm_section}'?", default=False):
                data.pop(rm_section, None)
                success(f"Removed section '{rm_section}'")
            continue

        # Edit the section
        data = _edit_section(data, section_key, task_type)


# Backward-compat alias used by older imports
config_command = config_main


# ---------------------------------------------------------------------------
# Subcommand: forge config schema
# ---------------------------------------------------------------------------


@config_app.command("schema")
def config_schema(
    section: str | None = typer.Option(  # noqa: UP007
        None,
        "--section",
        "-s",
        help="Export schema for a specific section only (e.g., model, training).",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Write schema to file instead of stdout.",
    ),
) -> None:
    """Export JSON Schema for ForgeML configuration."""
    import json as json_lib

    from forgeml.config.models import ForgeConfig

    schema = ForgeConfig.model_json_schema()

    # Add schema version
    from forgeml import __version__

    schema["$schema_version"] = __version__

    if section:
        model_name = _SECTION_TO_MODEL.get(section)
        if model_name is None:
            error(
                f"Unknown section: '{section}'. "
                f"Valid sections: {', '.join(sorted(_SECTION_TO_MODEL.keys()))}"
            )
            raise typer.Exit(code=2)
        defs = schema.get("$defs", {})
        if model_name not in defs:
            error(f"Section '{section}' model '{model_name}' not found in schema definitions.")
            raise typer.Exit(code=2)
        schema = defs[model_name]
        schema["$schema_version"] = __version__

    json_str = json_lib.dumps(schema, indent=2)

    if output:
        Path(output).write_text(json_str + "\n", encoding="utf-8")
        success(f"Schema written to {output}")
    else:
        typer.echo(json_str)


# ---------------------------------------------------------------------------
# Subcommand: forge config validate
# ---------------------------------------------------------------------------


@config_app.command("validate")
def config_validate(
    config: str = typer.Argument(..., help="Path to config YAML to validate."),
) -> None:
    """Validate a config file against the ForgeML schema."""
    from forgeml.config.loader import load_config
    from forgeml.exceptions import ConfigError as CfgError

    try:
        load_config(config)
    except CfgError as exc:
        if callbacks.json_mode:
            json_output({"valid": False, "errors": [str(exc)]})
        else:
            error(str(exc))
        raise typer.Exit(code=2) from None

    if callbacks.json_mode:
        json_output({"valid": True, "errors": []})
    else:
        success(f"Config '{config}' is valid.")
