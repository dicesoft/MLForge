"""forge init — project scaffolding command."""

from __future__ import annotations

import re
from pathlib import Path

import typer

from forgeml.cli import callbacks
from forgeml.cli.console import console, error, info, success, warning
from forgeml.constants import DEFAULT_CONFIG

init_app = typer.Typer(
    name="init",
    help="Initialize a new ForgeML project.",
    no_args_is_help=False,
)

VALID_TEMPLATES = (
    # Text Training
    "text/chat",
    "text/instruction",
    "text/completion",
    "text/code",
    # Text NLP Tasks
    "text/ner",
    "text/summarization",
    "text/translation",
    "text/qa",
    # Text Alignment
    "text/dpo",
    "text/rlhf",
    "text/kto",
    "text/orpo",
    # Embeddings
    "text/embedding",
    # Vision Training
    "vision/classification",
    "vision/object_detection",
    "vision/generation",
    # Audio Training
    "audio/asr",
    "audio/classification",
    # Multimodal Training
    "multimodal/vlm",
    # Tabular / Classical ML
    "tabular/classification",
    "tabular/regression",
    "tabular/timeseries",
)

# Map template names to their config/templates file stems.
_TEMPLATE_FILE_MAP: dict[str, str] = {
    "text/chat": "text-chat",
    "text/instruction": "text-instruction",
    "text/completion": "text-completion",
    "text/code": "text-code",
    "text/ner": "text-ner",
    "text/summarization": "text-summarization",
    "text/translation": "text-translation",
    "text/qa": "text-qa",
    "text/dpo": "text-dpo",
    "text/rlhf": "text-rlhf",
    "text/kto": "text-kto",
    "text/orpo": "text-orpo",
    "text/embedding": "text-embedding",
    "vision/classification": "vision-classification",
    "vision/object_detection": "vision-object-detection",
    "vision/generation": "vision-generation",
    "audio/asr": "audio-asr",
    "audio/classification": "audio-classification",
    "multimodal/vlm": "multimodal-vlm",
    "tabular/classification": "tabular-classification",
    "tabular/regression": "tabular-regression",
    "tabular/timeseries": "tabular-timeseries",
}


def _generate_iris_csv(path: Path) -> None:
    """Generate a small Iris-like classification dataset (pure stdlib)."""
    import csv
    import random as _rnd

    _rnd.seed(42)
    header = ["sepal_length", "sepal_width", "petal_length", "petal_width", "Species"]
    # Approximate Iris centroids for 3 classes
    centroids = [
        (5.0, 3.4, 1.5, 0.2, 0),  # Setosa
        (5.9, 2.8, 4.3, 1.3, 1),  # Versicolor
        (6.6, 3.0, 5.6, 2.0, 2),  # Virginica
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for _ in range(150):
            c = centroids[_rnd.randint(0, 2)]
            row = [
                round(c[0] + _rnd.gauss(0, 0.4), 1),
                round(c[1] + _rnd.gauss(0, 0.3), 1),
                round(c[2] + _rnd.gauss(0, 0.6), 1),
                round(c[3] + _rnd.gauss(0, 0.2), 1),
                c[4],
            ]
            writer.writerow(row)


def _generate_regression_csv(path: Path) -> None:
    """Generate a small regression dataset (auto-mpg-like, pure stdlib)."""
    import csv
    import random as _rnd

    _rnd.seed(42)
    header = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "mpg"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for _ in range(200):
            cyl = _rnd.choice([4, 4, 4, 6, 6, 8])
            disp = cyl * _rnd.uniform(15, 55)
            hp = 40 + disp * _rnd.uniform(0.2, 0.6)
            wt = 1500 + disp * _rnd.uniform(3, 8)
            acc = _rnd.uniform(8, 25)
            mpg = max(5.0, 50 - 0.005 * wt - 0.02 * hp + _rnd.gauss(0, 3))
            writer.writerow(
                [
                    cyl,
                    round(disp, 1),
                    round(hp, 1),
                    round(wt, 0),
                    round(acc, 1),
                    round(mpg, 1),
                ]
            )


def _generate_timeseries_csv(path: Path) -> None:
    """Generate a small time-series dataset with trend + seasonality."""
    import csv
    import math
    import random as _rnd
    from datetime import date, timedelta

    _rnd.seed(42)
    header = ["ds", "y"]
    start = date(2023, 1, 1)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(365):
            d = start + timedelta(days=i)
            trend = 100 + 0.05 * i
            seasonal = 10 * math.sin(2 * math.pi * i / 365)
            weekly = 5 * math.sin(2 * math.pi * i / 7)
            noise = _rnd.gauss(0, 3)
            writer.writerow([d.isoformat(), round(trend + seasonal + weekly + noise, 2)])


_GITIGNORE_CONTENT = """\
# ForgeML
.forgeml/
output/
checkpoints/

# Python
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.eggs/
*.egg

# Virtual environments
.venv/
venv/
env/

# ML artifacts
*.pt
*.bin
*.safetensors
*.gguf
wandb/
runs/
logs/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
"""


# ---------------------------------------------------------------------------
# Template + sample discovery
# ---------------------------------------------------------------------------


def _discover_template_files() -> dict[str, Path]:
    """Find template configs from ``configs/templates/`` in the repo root.

    Returns:
        ``{stem: path}`` mapping of discovered template YAML files.
    """
    from forgeml.venv.manager import _get_forgeml_source

    source = _get_forgeml_source()
    if source is None:
        return {}

    templates_dir = source / "configs" / "templates"
    if not templates_dir.is_dir():
        return {}

    return {p.stem: p for p in sorted(templates_dir.glob("*.yaml"))}


def _load_template_config(template: str) -> str | None:
    """Load config content for a template that lives in configs/templates/.

    Args:
        template: Template name (e.g. ``text/rlhf``).

    Returns:
        The YAML config content, or None if not found.
    """
    file_stem = _TEMPLATE_FILE_MAP.get(template)
    if file_stem is None:
        return None

    templates = _discover_template_files()
    path = templates.get(file_stem)
    if path is None:
        return None

    return path.read_text(encoding="utf-8")


def _discover_samples() -> dict[str, Path]:
    """Find sample configs from ``configs/samples/`` in the repo root.

    Returns:
        ``{stem: path}`` mapping of discovered sample YAML files.
    """
    from forgeml.venv.manager import _get_forgeml_source

    source = _get_forgeml_source()
    if source is None:
        return {}

    samples_dir = source / "configs" / "samples"
    if not samples_dir.is_dir():
        return {}

    return {p.stem: p for p in sorted(samples_dir.glob("*.yaml"))}


def _sample_description(path: Path) -> str:
    """Extract a short description from the first comment line of a sample."""
    try:
        with open(path, encoding="utf-8") as f:
            first_line = f.readline().strip()
        if "\u2014" in first_line:
            return first_line.split("\u2014", 1)[1].strip()
        return first_line.lstrip("# ").strip()
    except OSError:
        return path.stem


# ---------------------------------------------------------------------------
# Interactive prompts
# ---------------------------------------------------------------------------


def _prompt_template(samples: dict[str, Path]) -> str:
    """Interactively ask the user for a template (task type or sample)."""
    from beaupy import select

    options: list[str] = []
    keys: list[str | None] = []

    # --- Text Training ---
    options.append("\u2500\u2500\u2500 Text Training \u2500\u2500\u2500")
    keys.append(None)
    options.append("text/chat         \u2014 Conversational chat fine-tuning")
    keys.append("text/chat")
    options.append("text/instruction  \u2014 Instruction following")
    keys.append("text/instruction")
    options.append("text/completion   \u2014 Text completion fine-tuning")
    keys.append("text/completion")
    options.append("text/code         \u2014 Code generation fine-tuning")
    keys.append("text/code")

    # --- Text NLP Tasks ---
    options.append("\u2500\u2500\u2500 Text NLP Tasks \u2500\u2500\u2500")
    keys.append(None)
    options.append("text/ner          \u2014 Named Entity Recognition (BERT)")
    keys.append("text/ner")
    options.append("text/summarization\u2014 Text summarization (BART)")
    keys.append("text/summarization")
    options.append("text/translation  \u2014 Machine translation (MarianMT)")
    keys.append("text/translation")
    options.append("text/qa           \u2014 Extractive question answering (RoBERTa)")
    keys.append("text/qa")

    # --- Text Alignment ---
    options.append("\u2500\u2500\u2500 Text Alignment \u2500\u2500\u2500")
    keys.append(None)
    options.append("text/dpo          \u2014 Direct Preference Optimization")
    keys.append("text/dpo")
    options.append("text/rlhf         \u2014 RLHF with PPO")
    keys.append("text/rlhf")
    options.append("text/kto          \u2014 Kahneman-Tversky Optimization")
    keys.append("text/kto")
    options.append("text/orpo         \u2014 Odds Ratio Preference Optimization")
    keys.append("text/orpo")

    # --- Embeddings ---
    options.append("\u2500\u2500\u2500 Embeddings \u2500\u2500\u2500")
    keys.append(None)
    options.append("text/embedding    \u2014 Sentence embedding training")
    keys.append("text/embedding")

    # --- Vision Training ---
    options.append("\u2500\u2500\u2500 Vision Training \u2500\u2500\u2500")
    keys.append(None)
    options.append("vision/classification   \u2014 Image classification (ViT, timm)")
    keys.append("vision/classification")
    options.append("vision/object_detection \u2014 Object detection (YOLOv8)")
    keys.append("vision/object_detection")
    options.append("vision/generation       \u2014 Image generation (SDXL LoRA/DreamBooth)")
    keys.append("vision/generation")

    # --- Audio Training ---
    options.append("\u2500\u2500\u2500 Audio Training \u2500\u2500\u2500")
    keys.append(None)
    options.append("audio/asr             \u2014 Speech recognition (Whisper)")
    keys.append("audio/asr")
    options.append("audio/classification  \u2014 Audio classification (Wav2Vec2)")
    keys.append("audio/classification")

    # --- Multimodal Training ---
    options.append("\u2500\u2500\u2500 Multimodal Training \u2500\u2500\u2500")
    keys.append(None)
    options.append("multimodal/vlm        \u2014 Vision-Language Model (LLaVA)")
    keys.append("multimodal/vlm")

    # --- Tabular / Classical ML ---
    options.append("\u2500\u2500\u2500 Tabular / Classical ML \u2500\u2500\u2500")
    keys.append(None)
    options.append("tabular/classification \u2014 Classification (sklearn, XGBoost, LightGBM)")
    keys.append("tabular/classification")
    options.append("tabular/regression     \u2014 Regression (sklearn, XGBoost, LightGBM)")
    keys.append("tabular/regression")
    options.append("tabular/timeseries     \u2014 Time series forecasting (Prophet)")
    keys.append("tabular/timeseries")

    # --- Samples ---
    if samples:
        options.append("\u2500\u2500\u2500 Samples \u2500\u2500\u2500")
        keys.append(None)
        for name, path in samples.items():
            desc = _sample_description(path)
            options.append(f"{name:<18} \u2014 {desc}")
            keys.append(name)

    console.print("\n[bold]Select a template:[/bold]")
    selected = select(options, cursor_style="cyan", return_index=True)

    if selected is None:
        return "text/chat"

    # If user selected a separator, default to first option
    if keys[selected] is None:
        return "text/chat"

    return keys[selected]


def _prompt_model_name(template: str) -> str:
    """Interactively ask for a model name."""
    defaults = {
        "text/chat": "unsloth/Llama-3.2-3B",
        "text/instruction": "unsloth/Llama-3.2-3B",
        "text/completion": "unsloth/Llama-3.2-3B",
        "text/code": "Qwen/Qwen2.5-Coder-1.5B",
        "text/ner": "bert-base-cased",
        "text/summarization": "facebook/bart-base",
        "text/translation": "Helsinki-NLP/opus-mt-en-de",
        "text/qa": "deepset/roberta-base-squad2",
        "text/dpo": "unsloth/Llama-3.2-3B",
        "text/rlhf": "unsloth/Llama-3.2-3B",
        "text/kto": "unsloth/Llama-3.2-3B",
        "text/orpo": "unsloth/Llama-3.2-3B",
        "text/embedding": "BAAI/bge-base-en-v1.5",
        "vision/classification": "google/vit-base-patch16-224",
        "vision/object_detection": "yolov8n.pt",
        "vision/generation": "stabilityai/stable-diffusion-xl-base-1.0",
        "audio/asr": "openai/whisper-small",
        "audio/classification": "facebook/wav2vec2-base",
        "multimodal/vlm": "llava-hf/llava-1.5-7b-hf",
        "tabular/classification": "random_forest",
        "tabular/regression": "random_forest",
        "tabular/timeseries": "prophet",
    }
    default = defaults.get(template, "unsloth/Llama-3.2-3B")
    model_name: str = typer.prompt("Model name", default=default)

    # Warn if user entered a GGUF model repo name
    if "gguf" in model_name.lower():
        suggestion = re.sub(r"[-_]?[Gg][Gg][Uu][Ff]", "", model_name)
        warning(
            f"'{model_name}' looks like a GGUF model repo. "
            "GGUF repos cannot be used for training (they lack tokenizer files). "
            f"Consider using the base model instead: '{suggestion}'"
        )

    return model_name


def _prompt_dataset_path(template: str = "") -> str:
    """Interactively ask for a dataset name or path.

    Args:
        template: Template name used to determine a sensible default.
    """
    _dataset_defaults: dict[str, str] = {
        "text/ner": "conll2003",
        "text/summarization": "cnn_dailymail",
        "text/translation": "wmt16",
        "text/qa": "rajpurkar/squad_v2",
    }
    if template in _dataset_defaults:
        default = _dataset_defaults[template]
    elif template.startswith("vision/"):
        default = "./data/images"
    elif template.startswith("audio/"):
        default = "google/fleurs"
    elif template.startswith("multimodal/"):
        default = "HuggingFaceH4/llava-instruct-mix-vsft"
    elif template.startswith("tabular/"):
        default = "./data/train.csv"
    else:
        default = "philschmid/dolly-15k-oai-style"
    return typer.prompt("Dataset name or path", default=default)


def _prompt_dataset_size(template: str) -> int:
    """Interactively ask for a dataset size (number of samples)."""
    default = 1000
    value = typer.prompt(
        "Dataset size (number of samples, 0 = full dataset)",
        default=default,
        type=int,
    )
    return max(0, value)


def _prompt_epochs(template: str) -> int:
    """Interactively ask for number of training epochs."""
    # Alignment tasks default to 1 epoch
    alignment_tasks = ("text/dpo", "text/rlhf", "text/kto", "text/orpo")
    # Vision tasks have their own defaults
    vision_epoch_defaults = {
        "vision/classification": 10,
        "vision/object_detection": 100,
        "vision/generation": 1,  # Step-based, but 1 epoch as fallback
    }
    if template in alignment_tasks:
        default = 1
    elif template in vision_epoch_defaults:
        default = vision_epoch_defaults[template]
    elif template in VALID_TEMPLATES:
        default = 3
    else:
        # Sample templates — default to 1 (quick runs)
        default = 1
    value = typer.prompt("Number of epochs", default=default, type=int)
    return max(1, value)


def _prompt_num_classes(template: str) -> int:
    """Interactively ask for the number of classes to use (vision tasks only).

    Args:
        template: Template name.

    Returns:
        Number of classes (0 = all classes).
    """
    value = typer.prompt(
        "Number of classes (0 = all classes from dataset)",
        default=0,
        type=int,
    )
    return max(0, value)


def _prompt_val_split(template: str) -> float:
    """Interactively ask for validation split fraction.

    Args:
        template: Template name.

    Returns:
        Validation split fraction (0.0 = no validation split).
    """
    value = typer.prompt(
        "Validation split fraction (0.0 = no validation, 0.2 = 20%)",
        default=0.2,
        type=float,
    )
    return max(0.0, min(value, 0.5))


def _prompt_backend(template: str = "") -> str:
    """Interactively ask the user for a training backend.

    Args:
        template: Template name used to show modality-appropriate backends.
    """
    from beaupy import select

    if template.startswith("vision/"):
        # Vision-specific backends
        backend_map: dict[str, list[tuple[str, str]]] = {
            "vision/classification": [
                ("auto", "Auto-detect best available (Recommended)"),
                ("vision-classification", "HF Trainer + ViT/timm (CPU/MPS/CUDA)"),
            ],
            "vision/object_detection": [
                ("auto", "Auto-detect best available (Recommended)"),
                ("ultralytics", "Ultralytics YOLO (AGPL-3.0 license)"),
            ],
            "vision/generation": [
                ("auto", "Auto-detect best available (Recommended)"),
                ("diffusers", "HF Diffusers (LoRA/DreamBooth)"),
            ],
        }
        entries = backend_map.get(
            template,
            [("auto", "Auto-detect best available (Recommended)")],
        )
        options = [f"{key:<9} \u2014 {desc}" for key, desc in entries]
        keys = [key for key, _ in entries]
    elif template.startswith("audio/"):
        audio_backend_map: dict[str, list[tuple[str, str]]] = {
            "audio/asr": [
                ("auto", "Auto-detect best available (Recommended)"),
                ("whisper", "HF Whisper (Seq2SeqTrainer)"),
            ],
            "audio/classification": [
                ("auto", "Auto-detect best available (Recommended)"),
                ("audio-classification", "HF AutoModelForAudioClassification"),
            ],
        }
        entries = audio_backend_map.get(
            template,
            [("auto", "Auto-detect best available (Recommended)")],
        )
        options = [f"{key:<9} \u2014 {desc}" for key, desc in entries]
        keys = [key for key, _ in entries]
    elif template.startswith("multimodal/"):
        entries = [
            ("auto", "Auto-detect best available (Recommended)"),
            ("llava", "LLaVA VLM (LoRA fine-tuning)"),
        ]
        options = [f"{key:<9} \u2014 {desc}" for key, desc in entries]
        keys = [key for key, _ in entries]
    elif template.startswith("tabular/"):
        if template == "tabular/timeseries":
            entries = [
                ("auto", "Auto-detect best available (Recommended)"),
                ("prophet", "Prophet (time series forecasting)"),
            ]
        else:
            entries = [
                ("auto", "Auto-detect best available (Recommended)"),
                ("sklearn", "scikit-learn (RandomForest, SVM, etc.)"),
                ("xgboost", "XGBoost (gradient boosting, GPU support)"),
                ("lightgbm", "LightGBM (fast gradient boosting)"),
                ("catboost", "CatBoost (native categorical support)"),
            ]
        options = [f"{key:<9} \u2014 {desc}" for key, desc in entries]
        keys = [key for key, _ in entries]
    else:
        # Text backends
        options = [
            "auto     \u2014 Auto-detect best available (Recommended)",
            "trl      \u2014 HuggingFace TRL (CPU/MPS/CUDA)",
            "unsloth  \u2014 Unsloth (CUDA-optimized, faster)",
        ]
        keys = ["auto", "trl", "unsloth"]

    console.print("\n[bold]Select a backend:[/bold]")
    selected = select(options, cursor_style="cyan", return_index=True)

    if selected is None:
        return "auto"

    return keys[selected]


# ---------------------------------------------------------------------------
# Main command
# ---------------------------------------------------------------------------


def init_command(
    project_name: str = typer.Argument(
        ...,
        help="Name of the project directory to create.",
    ),
    template: str | None = typer.Option(  # noqa: UP007
        None,
        "--template",
        "-t",
        help="Config template (e.g. text/chat, text/code, text/dpo) or sample name.",
    ),
    no_interactive: bool = typer.Option(
        False,
        "--no-interactive",
        help="Skip interactive prompts, use defaults.",
    ),
) -> None:
    """Initialize a new ForgeML project.

    Creates a project directory with a forge.yaml config, .gitignore,
    and a ready-to-use virtual environment.
    """
    samples = _discover_samples()

    # Validate template if provided
    if template and template not in VALID_TEMPLATES and template not in samples:
        error(f"Unknown template: {template}")
        valid = list(VALID_TEMPLATES) + list(samples)
        info(f"Valid templates: {', '.join(valid)}")
        raise typer.Exit(code=2)

    project_dir = Path(project_name).resolve()

    # Check if directory already exists
    if project_dir.exists():
        error(f"Directory already exists: {project_dir}")
        raise typer.Exit(code=1)

    is_sample = template in samples if template else False

    # Interactive mode
    if not no_interactive and not callbacks.non_interactive and not template:
        console.print(f"\n[bold]Initializing ForgeML project:[/bold] {project_name}\n")
        template = _prompt_template(samples)
        is_sample = template in samples
        if not is_sample:
            model_name = _prompt_model_name(template)
            dataset_path = _prompt_dataset_path(template)
        else:
            model_name = None
            dataset_path = None
        # Always prompt for these (sample or template)
        dataset_size = _prompt_dataset_size(template)
        num_classes = _prompt_num_classes(template) if template.startswith("vision/") else 0
        val_split = _prompt_val_split(template)
        epochs = _prompt_epochs(template)
        backend = _prompt_backend(template)
    else:
        if not template:
            template = "text/chat"
        model_name = None
        dataset_path = None
        dataset_size = 0
        num_classes = 0
        val_split = 0.0
        epochs = 0
        backend = None

    # Create project structure
    project_dir.mkdir(parents=True)
    data_dir = project_dir / "data"
    data_dir.mkdir()

    # Generate sample data for tabular templates
    if template == "tabular/classification":
        _generate_iris_csv(data_dir / "train.csv")
        info("Generated sample classification dataset (Iris-like)")
    elif template == "tabular/regression":
        _generate_regression_csv(data_dir / "train.csv")
        info("Generated sample regression dataset (auto-mpg-like)")
    elif template == "tabular/timeseries":
        _generate_timeseries_csv(data_dir / "timeseries.csv")
        info("Generated sample time-series dataset")

    # Write config
    if is_sample:
        config_content = samples[template].read_text(encoding="utf-8")
    else:
        # Load from configs/templates/ files
        config_content = _load_template_config(template)
        if config_content is None:
            error(f"Template file not found for: {template}")
            raise typer.Exit(code=2)
        if model_name:
            # Replace the model name in the loaded template
            config_content = re.sub(
                r"(name:\s*)(\S+)",
                rf"\g<1>{model_name}",
                config_content,
                count=1,
            )
        if dataset_path:
            _is_local = (
                dataset_path.startswith("./")
                or dataset_path.startswith(".\\")
                or any(
                    dataset_path.endswith(ext) for ext in (".jsonl", ".json", ".csv", ".parquet")
                )
            )

            def _replace_dataset_field(m: re.Match[str]) -> str:
                indent = m.group(1)
                if _is_local:
                    return f"{indent}path: {dataset_path}"
                return f"{indent}name: {dataset_path}"

            replaced = False
            if "dataset:" in config_content:
                ds_start = config_content.index("dataset:")
                before = config_content[:ds_start]
                after = config_content[ds_start:]
                new_after, n = re.subn(
                    r"(  )(?:name|path):\s*\S+",
                    _replace_dataset_field,
                    after,
                    count=1,
                )
                if n > 0:
                    config_content = before + new_after
                    replaced = True
            if not replaced:
                config_content = re.sub(
                    r"(  )(?:name|path):\s*\S+",
                    _replace_dataset_field,
                    config_content,
                    count=1,
                )

    # Apply dataset_size, epochs, backend to BOTH samples and templates
    if dataset_size and dataset_size > 0:
        # Set max_samples instead of split slice (compatible with streaming)
        if re.search(r"#\s*max_samples:\s*\d+", config_content):
            # Uncomment and update commented max_samples line
            config_content = re.sub(
                r"#\s*max_samples:\s*\d+",
                f"max_samples: {dataset_size}",
                config_content,
                count=1,
            )
        elif re.search(r"max_samples:\s*\d+", config_content):
            # Update existing uncommented max_samples line
            config_content = re.sub(
                r"max_samples:\s*\d+",
                f"max_samples: {dataset_size}",
                config_content,
                count=1,
            )
        else:
            # No max_samples line exists — insert after split line
            config_content = re.sub(
                r"(split:\s*\S+[^\n]*)",
                rf"\1\n  max_samples: {dataset_size}",
                config_content,
                count=1,
            )
    elif dataset_size == 0:
        # User wants full dataset — comment out max_samples if uncommented
        config_content = re.sub(
            r"(\s*)(max_samples:\s*\d+)",
            r"\1# \2",
            config_content,
        )
    if epochs and epochs > 0:
        config_content = re.sub(r"epochs:\s*\d+", f"epochs: {epochs}", config_content)
    if backend and backend != "auto":
        config_content = config_content.replace("backend: auto", f"backend: {backend}")

    # Apply num_classes (vision tasks)
    if num_classes and num_classes > 0:
        if re.search(r"#\s*num_classes:\s*\d+", config_content):
            config_content = re.sub(
                r"#\s*num_classes:\s*\d+",
                f"num_classes: {num_classes}",
                config_content,
                count=1,
            )
        elif re.search(r"num_classes:\s*\d+", config_content):
            config_content = re.sub(
                r"num_classes:\s*\d+",
                f"num_classes: {num_classes}",
                config_content,
                count=1,
            )
        elif template.startswith("vision/"):
            # Insert after max_samples or split line
            if re.search(r"max_samples:\s*\S+", config_content):
                config_content = re.sub(
                    r"(max_samples:\s*\S+[^\n]*)",
                    rf"\1\n  num_classes: {num_classes}",
                    config_content,
                    count=1,
                )
            else:
                config_content = re.sub(
                    r"(split:\s*\S+[^\n]*)",
                    rf"\1\n  num_classes: {num_classes}",
                    config_content,
                    count=1,
                )

    # Apply val_split
    if val_split and val_split > 0.0:
        if re.search(r"#\s*val_split:\s*\S+", config_content):
            config_content = re.sub(
                r"#\s*val_split:\s*\S+",
                f"val_split: {val_split}",
                config_content,
                count=1,
            )
        elif re.search(r"val_split:\s*\S+", config_content):
            config_content = re.sub(
                r"val_split:\s*\S+",
                f"val_split: {val_split}",
                config_content,
                count=1,
            )
        else:
            # Insert after split or max_samples or num_classes line
            patterns = (
                r"num_classes:\s*\S+[^\n]*",
                r"max_samples:\s*\S+[^\n]*",
                r"split:\s*\S+[^\n]*",
            )
            for pattern in patterns:
                if re.search(pattern, config_content):
                    config_content = re.sub(
                        f"({pattern})",
                        rf"\1\n  val_split: {val_split}",
                        config_content,
                        count=1,
                    )
                    break

    config_path = project_dir / DEFAULT_CONFIG
    config_path.write_text(config_content, encoding="utf-8")

    # Write .gitignore
    gitignore_path = project_dir / ".gitignore"
    gitignore_path.write_text(_GITIGNORE_CONTENT, encoding="utf-8")

    # Set up project environment (venv + deps)
    venv_created = False
    info("Setting up project environment...")
    try:
        from forgeml.venv.manager import detect_extras_from_config, setup_project

        extras = detect_extras_from_config(config_path)
        venv_path = setup_project(project_dir, extras=extras)
        venv_created = True
        success(f"Virtual environment created: {venv_path.relative_to(project_dir)}")
    except Exception as exc:
        warning(f"Could not set up environment: {exc}")
        info("Create one manually: python -m venv .venv && pip install forgeml")

    # Success output
    console.print()
    success(f"Project created: {project_dir}")
    console.print()
    console.print("[bold]Project structure:[/bold]")
    console.print(f"  {project_name}/")
    console.print(f"  {project_name}/{DEFAULT_CONFIG}")
    console.print(f"  {project_name}/data/")
    console.print(f"  {project_name}/.gitignore")
    if venv_created:
        console.print(f"  {project_name}/.venv/")
        console.print(f"  {project_name}/pyproject.toml")
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  1. cd {project_name}")
    # Determine correct train subcommand from written config
    _task_type_str = ""
    try:
        import yaml as _yaml

        _cfg = _yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        _task = _cfg.get("task", {})
        _task_type_str = _task.get("type", "") if isinstance(_task, dict) else str(_task)
    except Exception:
        _task_type_str = template or ""
    if _task_type_str.startswith("vision/"):
        train_cmd = "vision"
    elif _task_type_str.startswith("audio/"):
        train_cmd = "audio"
    elif _task_type_str.startswith("multimodal/"):
        train_cmd = "multimodal"
    elif _task_type_str.startswith("tabular/"):
        train_cmd = "ml"
    else:
        train_cmd = "llm"
    console.print(f"  2. forge train {train_cmd} --config {DEFAULT_CONFIG}")
