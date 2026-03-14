# Phase 1 Technical Architecture: Core Text + llama.cpp

## Technical Architect Analysis — ForgeML Phase 1 (Weeks 1-4)

---

## Table of Contents

1. [Current State Assessment](#1-current-state-assessment)
2. [Complete Package Structure](#2-complete-package-structure)
3. [Dependency Graph](#3-dependency-graph)
4. [CLI Architecture (Typer Migration)](#4-cli-architecture-typer-migration)
5. [Task Type System](#5-task-type-system)
6. [Config System](#6-config-system)
7. [Backend Abstraction Layer](#7-backend-abstraction-layer)
8. [llama.cpp Integration](#8-llamacpp-integration)
9. [Data Layer](#9-data-layer)
10. [Monitoring Integration](#10-monitoring-integration)
11. [Hardware Detection](#11-hardware-detection)
12. [Data Flow Diagrams](#12-data-flow-diagrams)
13. [Module Dependency Diagram](#13-module-dependency-diagram)
14. [Type System and Validation](#14-type-system-and-validation)
15. [Unit Test Plan](#15-unit-test-plan)
16. [Performance Considerations](#16-performance-considerations)
17. [Complexity Estimates](#17-complexity-estimates)
18. [Implementation Order](#18-implementation-order)

---

## 1. Current State Assessment

### What Exists

| File | Contents | Status |
|------|----------|--------|
| `src/forgeml/__init__.py` | Version string `"0.1.0"` only | Keep, extend with lazy imports |
| `src/forgeml/cli.py` | Click-based CLI with `train`, `finetune`, `eval` stubs | **Replace entirely** (Typer migration) |
| `pyproject.toml` | Has `click`, `pyyaml`, `rich`; basic ruff/mypy/pytest config | **Rewrite dependencies** |
| `configs/example.yaml` | Legacy flat config (model/training/data/logging) | **Replace** with task-type configs |
| `tests/test_cli.py` | Two Click-based tests (`--version`, `--help`) | **Rewrite** for Typer |
| `tests/__init__.py` | Empty | Keep |
| `docs/ForgeML-Design-v2.md` | Full design document | Reference only |
| `docs/Documentation.md` | Placeholder architecture doc | Reference only |

### Breaking Changes Required

1. **Click to Typer migration** -- Entry point changes from `forgeml.cli:main` to `forgeml.cli.app:app` (wrapped in a callable)
2. **Flat CLI to nested command groups** -- `forge train llm` instead of `forge train`
3. **Config schema overhaul** -- New top-level keys: `task`, `model`, `dataset`, `training`, `output`, `ollama`, `llamacpp`
4. **Package restructure** -- Single `cli.py` file becomes `cli/` package with sub-command modules

---

## 2. Complete Package Structure

```
src/forgeml/
|-- __init__.py                          # Version, top-level lazy imports
|-- exceptions.py                        # ForgeML exception hierarchy
|-- constants.py                         # Global constants, paths, defaults
|
|-- cli/                                 # CLI layer (Typer)
|   |-- __init__.py                      # Typer app factory, version callback
|   |-- app.py                           # Root Typer app, sub-app registration
|   |-- train.py                         # `forge train llm` command
|   |-- convert.py                       # `forge convert gguf|quantize|imatrix`
|   |-- serve.py                         # `forge serve llamacpp|ollama`
|   |-- chat.py                          # `forge chat` interactive command
|   |-- hardware.py                      # `forge hardware` detection command
|   |-- init.py                          # `forge init` project scaffolding
|   |-- callbacks.py                     # Shared Typer callbacks (version, verbose)
|   |-- console.py                       # Rich console singleton + formatting helpers
|
|-- config/                              # Configuration system
|   |-- __init__.py                      # Public API: load_config, validate_config
|   |-- models.py                        # Pydantic models for all config sections
|   |-- loader.py                        # YAML loading, env var expansion, merging
|   |-- schema.py                        # JSON Schema generation from Pydantic models
|   |-- templates.py                     # Task-type template configs (text/chat, etc.)
|   |-- defaults.py                      # Default values per task type
|
|-- tasks/                               # Task type system
|   |-- __init__.py                      # Public API: TaskRegistry, resolve_task
|   |-- registry.py                      # Task registry (maps task type -> backend + config)
|   |-- types.py                         # Modality enum, TaskType dataclass, TaskInfo
|   |-- text.py                          # Text task definitions (chat, instruction, dpo, etc.)
|
|-- backends/                            # Backend abstraction layer
|   |-- __init__.py                      # Public API: BackendRegistry, get_backend
|   |-- base.py                          # BaseBackend ABC, LLMBackend ABC
|   |-- registry.py                      # Backend registry (discover + instantiate)
|   |-- result.py                        # TrainResult dataclass
|   |-- unsloth.py                       # Unsloth backend (SFT + QLoRA)
|   |-- trl.py                           # TRL backend (SFT + DPO)
|   |-- callbacks.py                     # Training callback protocol + implementations
|
|-- data/                                # Data loading and preprocessing
|   |-- __init__.py                      # Public API: load_dataset, detect_format
|   |-- loader.py                        # HF Datasets integration, local file loading
|   |-- formats.py                       # Format definitions + auto-detection
|   |-- processors.py                    # Text formatters (ChatML, Alpaca, ShareGPT, etc.)
|   |-- validation.py                    # Dataset validation, schema checks
|
|-- llamacpp/                            # llama.cpp integration
|   |-- __init__.py                      # Public API: LlamaCppManager, GGUFConverter
|   |-- manager.py                       # Clone, build, update, binary management
|   |-- converter.py                     # GGUF conversion (HF->GGUF, quantize, imatrix)
|   |-- server.py                        # llama-server subprocess management
|   |-- chat.py                          # llama-cli interactive chat wrapper
|   |-- ollama.py                        # Ollama Modelfile generation + registration
|   |-- types.py                         # QuantType enum, build config dataclasses
|
|-- hardware/                            # Hardware detection
|   |-- __init__.py                      # Public API: detect_hardware, recommend
|   |-- detection.py                     # GPU/CPU/RAM detection (nvidia-smi, etc.)
|   |-- matrix.py                        # TASK_HARDWARE_MATRIX recommendations
|   |-- types.py                         # HardwareInfo, GPUInfo dataclasses
|
|-- monitoring/                          # Experiment tracking
|   |-- __init__.py                      # Public API: setup_tracking, get_tracker
|   |-- tracker.py                       # Tracker protocol + MLflow/TensorBoard impl
|   |-- mlflow.py                        # MLflow integration
|   |-- tensorboard.py                   # TensorBoard integration
|   |-- callbacks.py                     # Training callbacks for metric logging
|
|-- utils/                               # Shared utilities
|   |-- __init__.py
|   |-- subprocess.py                    # Safe subprocess runner with streaming output
|   |-- imports.py                       # Lazy import helpers, dependency checking
|   |-- paths.py                         # Path resolution, ~/.forgeml management
|   |-- platform.py                      # OS/platform detection utilities
```

### Files to Create: 43 new Python files

### Files to Modify

| File | Change |
|------|--------|
| `src/forgeml/__init__.py` | Add lazy imports, public API |
| `src/forgeml/cli.py` | **Delete** -- replaced by `cli/` package |
| `pyproject.toml` | Rewrite dependencies, entry point |
| `configs/example.yaml` | **Delete** -- replaced by task-type templates |
| `tests/test_cli.py` | **Rewrite** for Typer |

---

## 3. Dependency Graph

### 3.1 Core Dependencies (`[project.dependencies]`)

These are installed with every `pip install forgeml`:

```toml
dependencies = [
    "typer[all]>=0.12",        # CLI framework (includes rich, shellingham)
    "rich>=13.0",              # Terminal formatting (also pulled by typer[all])
    "pyyaml>=6.0",             # YAML config parsing
    "pydantic>=2.7",           # Config validation, JSON Schema generation
    "platformdirs>=4.0",       # Cross-platform ~/.forgeml path
]
```

**Rationale:**
- `typer[all]` replaces `click` and bundles `rich` and `shellingham`
- `pydantic` replaces raw dataclasses for config validation and provides JSON Schema for free
- `platformdirs` gives us `user_data_dir()` for `~/.forgeml` across Windows/Linux/macOS
- Total install footprint: ~15 MB. No heavy ML deps in core.

### 3.2 Optional Dependency Groups (`[project.optional-dependencies]`)

```toml
[project.optional-dependencies]
# Development
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "pytest-mock>=3.14",
    "ruff>=0.4",
    "mypy>=1.10",
    "types-PyYAML>=6.0",
    "types-requests>=2.31",
]

# LLM Training (Phase 1)
llm = [
    "torch>=2.2",
    "transformers>=4.44",
    "datasets>=2.19",
    "accelerate>=0.33",
    "peft>=0.12",
    "bitsandbytes>=0.43",
    "trl>=0.9",
]

# Unsloth backend (optional on top of llm)
unsloth = [
    "forgeml[llm]",
    "unsloth[colab-new]>=2024.8",
]

# Monitoring
monitoring = [
    "mlflow>=2.14",
    "tensorboard>=2.17",
]

# All Phase 1 dependencies
all = [
    "forgeml[llm]",
    "forgeml[monitoring]",
]
```

### 3.3 Lazy Import Strategy

Heavy dependencies (`torch`, `transformers`, `unsloth`, `trl`, `mlflow`) must **never** be imported at module top level. Every backend module uses guarded imports:

```python
# src/forgeml/utils/imports.py

from importlib import import_module
from typing import Any

_IMPORT_ERRORS: dict[str, str] = {
    "torch": "Install PyTorch: pip install forgeml[llm]",
    "transformers": "Install transformers: pip install forgeml[llm]",
    "datasets": "Install datasets: pip install forgeml[llm]",
    "trl": "Install TRL: pip install forgeml[llm]",
    "unsloth": "Install Unsloth: pip install forgeml[unsloth]",
    "mlflow": "Install MLflow: pip install forgeml[monitoring]",
    "tensorboard": "Install TensorBoard: pip install forgeml[monitoring]",
    "peft": "Install PEFT: pip install forgeml[llm]",
    "bitsandbytes": "Install bitsandbytes: pip install forgeml[llm]",
    "accelerate": "Install Accelerate: pip install forgeml[llm]",
}

def require_import(module_name: str) -> Any:
    """Import a module, raising a helpful error if missing."""
    try:
        return import_module(module_name)
    except ImportError:
        msg = _IMPORT_ERRORS.get(module_name, f"Install {module_name}: pip install {module_name}")
        raise ImportError(
            f"{module_name} is not installed. {msg}"
        ) from None

def is_available(module_name: str) -> bool:
    """Check if a module is available without importing it."""
    try:
        import_module(module_name)
        return True
    except ImportError:
        return False
```

**Rule:** The CLI must boot in <200ms with zero ML imports. All `forge` commands that do not require training (e.g., `forge hardware`, `forge init`, `forge --help`) run without `torch`.

---

## 4. CLI Architecture (Typer Migration)

### 4.1 App Structure

```python
# src/forgeml/cli/app.py

import typer

from forgeml.cli.callbacks import version_callback

# Root app
app = typer.Typer(
    name="forge",
    help="ForgeML -- Universal CLI ML & LLM Training Toolkit",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_enable=True,
)

# Sub-apps (command groups)
train_app = typer.Typer(name="train", help="Train models", no_args_is_help=True)
convert_app = typer.Typer(name="convert", help="Convert and quantize models", no_args_is_help=True)
serve_app = typer.Typer(name="serve", help="Serve models for inference", no_args_is_help=True)

# Register sub-apps
app.add_typer(train_app, name="train")
app.add_typer(convert_app, name="convert")
app.add_typer(serve_app, name="serve")

# Version flag
@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-V",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """ForgeML -- Universal CLI ML & LLM Training Toolkit."""
```

### 4.2 Command Registration

```python
# src/forgeml/cli/train.py
from forgeml.cli.app import train_app

@train_app.command(name="llm")
def train_llm(
    config: Path = typer.Option(..., "--config", "-c", help="Training config YAML"),
    task: str = typer.Option(None, "--task", "-t", help="Task type override (e.g., text/chat)"),
    backend: str = typer.Option(None, "--backend", "-b", help="Backend override"),
    model: str = typer.Option(None, "--model", "-m", help="Model name/path override"),
    resume: Path = typer.Option(None, "--resume", help="Resume from checkpoint"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate config without training"),
) -> None:
    """Train or fine-tune a large language model."""
    ...
```

### 4.3 Complete Command Map (Phase 1)

```
forge
|-- --version / -V
|-- --help
|
|-- init                          # forge init <project_name> --template <task_type>
|-- hardware                      # forge hardware [--json] [--task <task_type>]
|-- chat                          # forge chat --model <path> [options]
|
|-- train
|   |-- llm                       # forge train llm --config <yaml> [overrides]
|
|-- convert
|   |-- gguf                      # forge convert gguf --model <path> [options]
|   |-- quantize                  # forge convert quantize --input <gguf> --quant <type>
|   |-- imatrix                   # forge convert imatrix --model <gguf> --dataset <path>
|
|-- serve
    |-- llamacpp                  # forge serve llamacpp --model <gguf> [options]
    |-- ollama                    # forge serve ollama --model <gguf> --name <name>
```

### 4.4 Entry Point Change

```toml
# pyproject.toml
[project.scripts]
forge = "forgeml.cli:run"
forgeml = "forgeml.cli:run"   # backward compat alias
```

```python
# src/forgeml/cli/__init__.py
from forgeml.cli.app import app

def run() -> None:
    """Entry point wrapper for pyproject.toml scripts."""
    app()
```

Two entry points (`forge` and `forgeml`) for discoverability. `forge` is the primary short-form.

---

## 5. Task Type System

### 5.1 Core Types

```python
# src/forgeml/tasks/types.py

from enum import Enum
from dataclasses import dataclass, field

class Modality(Enum):
    TEXT = "text"
    VISION = "vision"
    AUDIO = "audio"
    MULTIMODAL = "multimodal"
    TABULAR = "tabular"

@dataclass(frozen=True)
class TaskType:
    """Immutable task type identifier."""
    modality: Modality
    task: str            # e.g., "chat", "instruction", "dpo"

    @classmethod
    def from_string(cls, s: str) -> "TaskType":
        """Parse 'text/chat' into TaskType(Modality.TEXT, 'chat')."""
        parts = s.strip().split("/", 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid task type '{s}'. Expected 'modality/task' (e.g., 'text/chat').")
        modality = Modality(parts[0])
        return cls(modality=modality, task=parts[1])

    def __str__(self) -> str:
        return f"{self.modality.value}/{self.task}"

@dataclass
class TaskInfo:
    """Metadata about a registered task type."""
    task_type: TaskType
    description: str
    supported_formats: list[str]
    default_backend: str
    supported_backends: list[str]
    default_config: dict[str, object] = field(default_factory=dict)
```

### 5.2 Task Registry

```python
# src/forgeml/tasks/registry.py

from forgeml.tasks.types import TaskType, TaskInfo

class TaskRegistry:
    """Singleton registry mapping task types to their metadata."""

    _instance: "TaskRegistry | None" = None
    _tasks: dict[str, TaskInfo]

    def __new__(cls) -> "TaskRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tasks = {}
        return cls._instance

    def register(self, info: TaskInfo) -> None:
        key = str(info.task_type)
        self._tasks[key] = info

    def get(self, task_type: str | TaskType) -> TaskInfo:
        key = str(task_type)
        if key not in self._tasks:
            raise ValueError(f"Unknown task type: {key}")
        return self._tasks[key]

    def list_tasks(self, modality: str | None = None) -> list[TaskInfo]:
        tasks = list(self._tasks.values())
        if modality:
            tasks = [t for t in tasks if t.task_type.modality.value == modality]
        return tasks

    def resolve_backend(self, task_type: str | TaskType) -> str:
        """Return the default backend name for a task type."""
        return self.get(task_type).default_backend
```

### 5.3 Phase 1 Task Registrations

```python
# src/forgeml/tasks/text.py

from forgeml.tasks.types import Modality, TaskType, TaskInfo
from forgeml.tasks.registry import TaskRegistry

def register_text_tasks() -> None:
    """Register all Phase 1 text task types."""
    registry = TaskRegistry()

    registry.register(TaskInfo(
        task_type=TaskType(Modality.TEXT, "chat"),
        description="Multi-turn conversational fine-tuning (ChatML, ShareGPT)",
        supported_formats=["chatml", "sharegpt", "openai", "llama3", "vicuna", "zephyr"],
        default_backend="unsloth",
        supported_backends=["unsloth", "trl"],
    ))

    registry.register(TaskInfo(
        task_type=TaskType(Modality.TEXT, "instruction"),
        description="Single-turn instruction-following fine-tuning (Alpaca, OpenOrca)",
        supported_formats=["alpaca", "dolly", "openorca", "oasst", "custom"],
        default_backend="unsloth",
        supported_backends=["unsloth", "trl"],
    ))

    registry.register(TaskInfo(
        task_type=TaskType(Modality.TEXT, "completion"),
        description="Causal language modeling / continued pretraining",
        supported_formats=["raw", "jsonl", "txt", "parquet"],
        default_backend="trl",
        supported_backends=["trl"],
    ))

    registry.register(TaskInfo(
        task_type=TaskType(Modality.TEXT, "dpo"),
        description="Direct Preference Optimization (chosen/rejected pairs)",
        supported_formats=["dpo_pairs", "ultrafeedback", "orca_dpo", "custom"],
        default_backend="trl",
        supported_backends=["trl"],
    ))
```

### 5.4 Task Resolution Flow

```
User provides config.yaml with `task.type: "text/chat"`
    |
    v
TaskType.from_string("text/chat")
    |
    v
TaskRegistry.get("text/chat") -> TaskInfo
    |
    +--> TaskInfo.default_backend = "unsloth"
    +--> TaskInfo.supported_formats = ["chatml", "sharegpt", ...]
    |
    v
BackendRegistry.get("unsloth") -> UnslothBackend instance
    |
    v
UnslothBackend.train(validated_config) -> TrainResult
```

---

## 6. Config System

### 6.1 Pydantic Models

```python
# src/forgeml/config/models.py

from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

class TaskConfig(BaseModel):
    """Task type and format configuration."""
    type: str = Field(..., description="Task type (e.g., 'text/chat')")
    format: str = Field("auto", description="Dataset format")
    template: dict[str, Any] = Field(default_factory=dict)
    preprocessing: dict[str, Any] = Field(default_factory=dict)

class ModelConfig(BaseModel):
    """Model specification."""
    base: str = Field(..., description="HuggingFace model ID or local path")
    dtype: str = Field("auto", description="Model dtype: auto, float16, bfloat16, float32")
    trust_remote_code: bool = Field(False)

class LoRAConfig(BaseModel):
    """LoRA adapter configuration."""
    enabled: bool = True
    rank: int = Field(32, ge=1, le=512)
    alpha: int = Field(64, ge=1)
    dropout: float = Field(0.05, ge=0.0, le=1.0)
    target_modules: str | list[str] = "auto"

class TrainingConfig(BaseModel):
    """Training hyperparameters."""
    backend: str = Field("auto", description="Training backend: auto, unsloth, trl")
    method: str = Field("sft", description="Training method: sft, dpo")
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    quantization: str = Field("4bit", description="Quantization: none, 4bit, 8bit")
    epochs: int = Field(3, ge=1)
    batch_size: int = Field(4, ge=1)
    gradient_accumulation_steps: int = Field(4, ge=1)
    learning_rate: float = Field(2e-4, gt=0)
    lr_scheduler: str = "cosine"
    warmup_ratio: float = Field(0.03, ge=0.0, le=1.0)
    max_seq_length: int = Field(4096, ge=64)
    optimizer: str = "adamw_8bit"
    gradient_checkpointing: bool = True
    mixed_precision: str = Field("bf16", description="bf16, fp16, fp32")
    max_grad_norm: float = Field(1.0, ge=0.0)
    seed: int = 42

    # DPO-specific
    dpo: dict[str, Any] | None = None

class DatasetConfig(BaseModel):
    """Dataset source and processing."""
    source: str = Field(..., description="HF dataset ID, local path, or URL")
    split: str = "train"
    validation_split: float | str = Field(0.05, description="Fraction or split name")
    max_samples: int | None = None
    columns: dict[str, str] = Field(default_factory=dict)

class OutputConfig(BaseModel):
    """Output and export configuration."""
    dir: str = "./output"
    merge_lora: bool = True
    export: list[dict[str, Any]] = Field(default_factory=list)

class LlamaCppConfig(BaseModel):
    """llama.cpp conversion and serving settings."""
    path: str = "~/.forgeml/llama.cpp"
    build: dict[str, Any] = Field(default_factory=lambda: {"backend": "auto"})
    conversion: dict[str, Any] = Field(default_factory=lambda: {
        "output_dir": "./models/gguf",
        "default_type": "f16",
    })
    quantization: dict[str, Any] = Field(default_factory=lambda: {
        "default_method": "q4_k_m",
    })
    inference: dict[str, Any] = Field(default_factory=dict)
    server: dict[str, Any] = Field(default_factory=dict)

class OllamaConfig(BaseModel):
    """Ollama Modelfile generation settings."""
    name: str = Field(..., description="Ollama model name")
    template: str = "auto"
    system: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

class MonitoringConfig(BaseModel):
    """Experiment tracking configuration."""
    enabled: bool = True
    backend: str = "mlflow"  # mlflow, tensorboard, both
    mlflow: dict[str, Any] = Field(default_factory=lambda: {
        "tracking_uri": "./mlruns",
        "experiment_name": "forgeml",
    })
    tensorboard: dict[str, Any] = Field(default_factory=lambda: {
        "log_dir": "./runs",
    })

class ForgeConfig(BaseModel):
    """Root configuration model -- the complete forge.yaml schema."""
    task: TaskConfig
    model: ModelConfig
    dataset: DatasetConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    llamacpp: LlamaCppConfig = Field(default_factory=LlamaCppConfig)
    ollama: OllamaConfig | None = None
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)

    @model_validator(mode="after")
    def validate_task_backend_compat(self) -> "ForgeConfig":
        """Validate that the chosen backend supports the declared task."""
        # Deferred validation -- imports TaskRegistry only when called
        return self
```

### 6.2 Config Loader

```python
# src/forgeml/config/loader.py

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from forgeml.config.models import ForgeConfig

def load_config(
    config_path: Path,
    overrides: dict[str, Any] | None = None,
) -> ForgeConfig:
    """
    Load and validate a ForgeML config file.

    Priority: CLI overrides > YAML values > defaults
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    if overrides:
        raw = _deep_merge(raw, overrides)

    try:
        return ForgeConfig.model_validate(raw)
    except ValidationError as e:
        # Re-raise with user-friendly error formatting
        raise ConfigError(f"Invalid config at {config_path}:\n{e}") from e

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
```

### 6.3 JSON Schema Generation

```python
# src/forgeml/config/schema.py

import json
from pathlib import Path

from forgeml.config.models import ForgeConfig

def generate_json_schema(output_path: Path | None = None) -> dict:
    """Generate JSON Schema from the Pydantic config model."""
    schema = ForgeConfig.model_json_schema()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(schema, f, indent=2)
    return schema
```

### 6.4 Config Merge Priority

```
                     Highest priority
                          |
                    CLI arguments
                  (--model, --task, etc.)
                          |
                    YAML config file
                   (forge.yaml values)
                          |
                   Task-type defaults
               (from templates.py per task)
                          |
                   Pydantic defaults
                (from config/models.py)
                          |
                     Lowest priority
```

### 6.5 Template Configs

Templates are bundled Python dicts (not shipped YAML files) that provide sensible defaults per task type:

```python
# src/forgeml/config/templates.py

TEMPLATES: dict[str, dict] = {
    "text/chat": {
        "task": {"type": "text/chat", "format": "chatml"},
        "training": {
            "backend": "unsloth",
            "method": "sft",
            "lora": {"enabled": True, "rank": 32, "alpha": 64},
            "quantization": "4bit",
            "epochs": 3,
            "max_seq_length": 4096,
            "optimizer": "adamw_8bit",
        },
        "output": {"merge_lora": True},
    },
    "text/instruction": {
        "task": {"type": "text/instruction", "format": "alpaca"},
        "training": {
            "backend": "unsloth",
            "method": "sft",
            "lora": {"enabled": True, "rank": 16, "alpha": 32},
            "quantization": "4bit",
            "epochs": 3,
            "max_seq_length": 2048,
        },
    },
    "text/dpo": {
        "task": {"type": "text/dpo", "format": "dpo_pairs"},
        "training": {
            "backend": "trl",
            "method": "dpo",
            "dpo": {"beta": 0.1, "loss_type": "sigmoid"},
            "lora": {"enabled": True, "rank": 16, "alpha": 32},
            "quantization": "4bit",
            "epochs": 1,
        },
    },
}
```

---

## 7. Backend Abstraction Layer

### 7.1 Base Interface

```python
# src/forgeml/backends/base.py

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from forgeml.backends.result import TrainResult
from forgeml.tasks.types import Modality

class BaseBackend(ABC):
    """Abstract base for all training backends."""

    @abstractmethod
    def name(self) -> str:
        """Unique backend identifier (e.g., 'unsloth')."""
        ...

    @abstractmethod
    def modality(self) -> Modality:
        """Which modality this backend serves."""
        ...

    @abstractmethod
    def supported_tasks(self) -> list[str]:
        """List of task strings this backend can handle (e.g., ['text/chat', 'text/instruction'])."""
        ...

    @abstractmethod
    def check_requirements(self) -> tuple[bool, str]:
        """
        Check if all dependencies are available.
        Returns (is_ready, message).
        """
        ...

    @abstractmethod
    def train(self, config: dict[str, Any], callbacks: list | None = None) -> TrainResult:
        """Execute training. Config is the validated ForgeConfig as a dict."""
        ...

    @abstractmethod
    def estimate_resources(self, config: dict[str, Any]) -> dict[str, float]:
        """Estimate VRAM (GB), RAM (GB), disk (GB) required."""
        ...


class LLMBackend(BaseBackend):
    """Extended interface for text/LLM backends."""

    def modality(self) -> Modality:
        return Modality.TEXT

    @abstractmethod
    def supported_methods(self) -> list[str]:
        """Training methods: sft, dpo, etc."""
        ...

    @abstractmethod
    def resume(self, checkpoint: Path, config: dict[str, Any]) -> TrainResult:
        """Resume training from a checkpoint."""
        ...
```

### 7.2 TrainResult

```python
# src/forgeml/backends/result.py

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forgeml.tasks.types import Modality

@dataclass
class TrainResult:
    """Standardized result from any training run."""
    model_path: Path
    metrics: dict[str, float]
    run_id: str
    backend: str
    task_type: str
    modality: Modality
    config: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)
    duration_seconds: float = 0.0
    checkpoint_paths: list[Path] = field(default_factory=list)
```

### 7.3 Backend Registry

```python
# src/forgeml/backends/registry.py

from forgeml.backends.base import BaseBackend
from forgeml.utils.imports import is_available

class BackendRegistry:
    """Discover and instantiate training backends."""

    _instance: "BackendRegistry | None" = None
    _backends: dict[str, type[BaseBackend]]

    def __new__(cls) -> "BackendRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._backends = {}
        return cls._instance

    def register(self, backend_cls: type[BaseBackend]) -> None:
        # Use a temporary instance to get the name
        # Backends must have a no-arg constructor for registration
        name = backend_cls.__name__.lower().replace("backend", "")
        self._backends[name] = backend_cls

    def get(self, name: str) -> BaseBackend:
        if name not in self._backends:
            available = ", ".join(sorted(self._backends.keys()))
            raise ValueError(f"Unknown backend '{name}'. Available: {available}")
        return self._backends[name]()

    def get_for_task(self, task_type: str) -> BaseBackend:
        """Find best available backend for a task type."""
        for cls in self._backends.values():
            instance = cls()
            if task_type in instance.supported_tasks():
                ok, _ = instance.check_requirements()
                if ok:
                    return instance
        raise RuntimeError(f"No available backend for task '{task_type}'")

    def list_available(self) -> list[str]:
        result = []
        for name, cls in self._backends.items():
            instance = cls()
            ok, _ = instance.check_requirements()
            if ok:
                result.append(name)
        return result

def _auto_discover() -> None:
    """Register all known backends (lazy, checks availability)."""
    registry = BackendRegistry()

    # Always try to register -- check_requirements handles missing deps
    from forgeml.backends.unsloth import UnslothBackend
    registry.register(UnslothBackend)

    from forgeml.backends.trl import TRLBackend
    registry.register(TRLBackend)
```

### 7.4 Unsloth Backend (Sketch)

```python
# src/forgeml/backends/unsloth.py

from pathlib import Path
from typing import Any

from forgeml.backends.base import LLMBackend
from forgeml.backends.result import TrainResult
from forgeml.utils.imports import require_import, is_available

class UnslothBackend(LLMBackend):
    def name(self) -> str:
        return "unsloth"

    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction", "text/completion", "text/code"]

    def supported_methods(self) -> list[str]:
        return ["sft"]

    def check_requirements(self) -> tuple[bool, str]:
        if not is_available("unsloth"):
            return False, "Unsloth not installed. Run: pip install forgeml[unsloth]"
        if not is_available("torch"):
            return False, "PyTorch not installed. Run: pip install forgeml[llm]"
        return True, "Ready"

    def estimate_resources(self, config: dict[str, Any]) -> dict[str, float]:
        # Rough heuristic based on model size and quantization
        ...

    def train(self, config: dict[str, Any], callbacks: list | None = None) -> TrainResult:
        unsloth = require_import("unsloth")
        FastLanguageModel = unsloth.FastLanguageModel
        # ... full training implementation
        ...

    def resume(self, checkpoint: Path, config: dict[str, Any]) -> TrainResult:
        ...
```

### 7.5 TRL Backend (Sketch)

```python
# src/forgeml/backends/trl.py

class TRLBackend(LLMBackend):
    def name(self) -> str:
        return "trl"

    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction", "text/completion", "text/code", "text/dpo"]

    def supported_methods(self) -> list[str]:
        return ["sft", "dpo"]

    def check_requirements(self) -> tuple[bool, str]:
        if not is_available("trl"):
            return False, "TRL not installed. Run: pip install forgeml[llm]"
        return True, "Ready"

    def train(self, config: dict[str, Any], callbacks: list | None = None) -> TrainResult:
        method = config["training"]["method"]
        if method == "sft":
            return self._train_sft(config, callbacks)
        elif method == "dpo":
            return self._train_dpo(config, callbacks)
        raise ValueError(f"Unsupported method: {method}")

    def _train_sft(self, config: dict, callbacks: list | None) -> TrainResult:
        trl = require_import("trl")
        SFTTrainer = trl.SFTTrainer
        # ... SFT training loop
        ...

    def _train_dpo(self, config: dict, callbacks: list | None) -> TrainResult:
        trl = require_import("trl")
        DPOTrainer = trl.DPOTrainer
        # ... DPO training loop
        ...
```

### 7.6 Training Callbacks

```python
# src/forgeml/backends/callbacks.py

from typing import Protocol, Any

class TrainingCallback(Protocol):
    """Protocol for training event callbacks."""

    def on_train_begin(self, config: dict[str, Any]) -> None: ...
    def on_train_end(self, result: Any) -> None: ...
    def on_epoch_begin(self, epoch: int) -> None: ...
    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None: ...
    def on_step(self, step: int, loss: float, lr: float) -> None: ...
    def on_log(self, metrics: dict[str, float]) -> None: ...
    def on_save(self, checkpoint_path: str) -> None: ...
```

---

## 8. llama.cpp Integration

### 8.1 LlamaCppManager

```python
# src/forgeml/llamacpp/manager.py

import platform
import shutil
import subprocess
from pathlib import Path

from platformdirs import user_data_dir

from forgeml.utils.subprocess import run_command, StreamingProcess
from forgeml.utils.platform import detect_gpu_backend

class LlamaCppManager:
    """Manages llama.cpp installation, building, and updates."""

    REPO_URL = "https://github.com/ggerganov/llama.cpp"

    def __init__(self, install_path: Path | None = None) -> None:
        self.install_path = install_path or Path(user_data_dir("forgeml")) / "llama.cpp"
        self._build_dir = self.install_path / "build"

    # --- Installation ---

    def is_installed(self) -> bool:
        """Check if llama.cpp is cloned and built."""
        return (self.install_path / ".git").is_dir() and self._any_binary_exists()

    def ensure_installed(self) -> Path:
        """Clone + build if not present. Returns path to binary directory."""
        if not self.is_installed():
            self.clone_and_build()
        return self.bin_dir()

    def clone_and_build(self, backend: str = "auto") -> None:
        """Clone repo and build with CMake."""
        if not (self.install_path / ".git").is_dir():
            self._clone()
        self.build(backend)

    def update_and_rebuild(self, backend: str = "auto") -> None:
        """Pull latest and rebuild."""
        run_command(["git", "pull"], cwd=self.install_path)
        self.build(backend)

    # --- Building ---

    def detect_backend(self) -> str:
        """Auto-detect best compute backend for llama.cpp."""
        return detect_gpu_backend()  # cuda | rocm | metal | vulkan | cpu

    def build(self, backend: str = "auto") -> None:
        """Build llama.cpp with CMake for the specified backend."""
        if backend == "auto":
            backend = self.detect_backend()

        cmake_flags = self._cmake_flags_for_backend(backend)

        # Clean previous build
        if self._build_dir.exists():
            shutil.rmtree(self._build_dir)
        self._build_dir.mkdir(parents=True)

        # Configure
        run_command(
            ["cmake", "-B", str(self._build_dir), *cmake_flags],
            cwd=self.install_path,
            desc="Configuring llama.cpp",
        )

        # Build (parallel)
        jobs = str(max(1, (os.cpu_count() or 1) // 2))
        run_command(
            ["cmake", "--build", str(self._build_dir), "--config", "Release", "-j", jobs],
            cwd=self.install_path,
            desc="Building llama.cpp",
        )

    # --- Binary Access ---

    def bin_dir(self) -> Path:
        """Return the directory containing built binaries."""
        # On Windows, binaries are in build/bin/Release/ or build/bin/
        # On Linux/macOS, binaries are in build/bin/
        candidates = [
            self._build_dir / "bin" / "Release",
            self._build_dir / "bin",
            self._build_dir,
        ]
        for d in candidates:
            if d.is_dir() and any(d.iterdir()):
                return d
        raise FileNotFoundError("llama.cpp binaries not found. Build may have failed.")

    def get_binary(self, name: str) -> Path:
        """Get path to a specific binary (e.g., 'llama-quantize')."""
        bin_path = self.bin_dir() / name
        if platform.system() == "Windows":
            bin_path = bin_path.with_suffix(".exe")
        if not bin_path.exists():
            raise FileNotFoundError(f"Binary '{name}' not found at {bin_path}")
        return bin_path

    def get_convert_script(self) -> Path:
        """Get path to convert_hf_to_gguf.py."""
        script = self.install_path / "convert_hf_to_gguf.py"
        if not script.exists():
            raise FileNotFoundError(f"Conversion script not found at {script}")
        return script

    # --- Internal ---

    def _clone(self) -> None:
        self.install_path.parent.mkdir(parents=True, exist_ok=True)
        run_command(
            ["git", "clone", "--depth", "1", self.REPO_URL, str(self.install_path)],
            desc="Cloning llama.cpp",
        )

    def _cmake_flags_for_backend(self, backend: str) -> list[str]:
        flags: dict[str, list[str]] = {
            "cuda":   ["-DGGML_CUDA=ON"],
            "rocm":   ["-DGGML_HIP=ON"],
            "metal":  ["-DGGML_METAL=ON"],
            "vulkan": ["-DGGML_VULKAN=ON"],
            "cpu":    [],
        }
        return flags.get(backend, [])

    def _any_binary_exists(self) -> bool:
        try:
            self.bin_dir()
            return True
        except FileNotFoundError:
            return False
```

### 8.2 GGUFConverter

```python
# src/forgeml/llamacpp/converter.py

import sys
from pathlib import Path

from forgeml.llamacpp.manager import LlamaCppManager
from forgeml.utils.subprocess import run_command

class GGUFConverter:
    """Wraps llama.cpp conversion and quantization binaries."""

    def __init__(self, manager: LlamaCppManager | None = None) -> None:
        self.manager = manager or LlamaCppManager()

    def convert_hf_to_gguf(
        self,
        model_path: Path,
        output: Path,
        dtype: str = "f16",
        vocab_type: str = "auto",
        pad_vocab: bool = False,
    ) -> Path:
        """Convert a HuggingFace model to GGUF format."""
        self.manager.ensure_installed()
        script = self.manager.get_convert_script()

        cmd = [
            sys.executable, str(script),
            str(model_path),
            "--outfile", str(output),
            "--outtype", dtype,
        ]
        if vocab_type != "auto":
            cmd.extend(["--vocab-type", vocab_type])
        if pad_vocab:
            cmd.append("--pad-vocab")

        output.parent.mkdir(parents=True, exist_ok=True)
        run_command(cmd, desc=f"Converting to GGUF ({dtype})")
        return output

    def quantize(
        self,
        input_gguf: Path,
        output: Path,
        quant_type: str,
        imatrix: Path | None = None,
        threads: int = 0,
    ) -> Path:
        """Quantize a GGUF model."""
        self.manager.ensure_installed()
        binary = self.manager.get_binary("llama-quantize")

        cmd = [str(binary)]
        if imatrix:
            cmd.extend(["--imatrix", str(imatrix)])
        if threads > 0:
            cmd.extend(["--threads", str(threads)])
        cmd.extend([str(input_gguf), str(output), quant_type])

        output.parent.mkdir(parents=True, exist_ok=True)
        run_command(cmd, desc=f"Quantizing to {quant_type}")
        return output

    def generate_imatrix(
        self,
        model_gguf: Path,
        dataset: Path,
        output: Path,
        chunks: int = 512,
        ctx_size: int = 512,
    ) -> Path:
        """Generate importance matrix for quantization."""
        self.manager.ensure_installed()
        binary = self.manager.get_binary("llama-imatrix")

        cmd = [
            str(binary),
            "-m", str(model_gguf),
            "-f", str(dataset),
            "-o", str(output),
            "--chunks", str(chunks),
            "-c", str(ctx_size),
        ]

        output.parent.mkdir(parents=True, exist_ok=True)
        run_command(cmd, desc="Generating importance matrix")
        return output

    def batch_quantize(
        self,
        input_gguf: Path,
        output_dir: Path,
        quant_types: list[str],
        imatrix: Path | None = None,
        naming: str = "{stem}-{quant}.gguf",
    ) -> list[Path]:
        """Quantize to multiple formats in sequence."""
        results = []
        for qt in quant_types:
            filename = naming.format(stem=input_gguf.stem, quant=qt)
            output = output_dir / filename
            self.quantize(input_gguf, output, qt, imatrix=imatrix)
            results.append(output)
        return results
```

### 8.3 llama.cpp Server Management

```python
# src/forgeml/llamacpp/server.py

import signal
import subprocess
from pathlib import Path
from typing import Any

from forgeml.llamacpp.manager import LlamaCppManager

class LlamaCppServer:
    """Manage a llama-server subprocess."""

    def __init__(self, manager: LlamaCppManager | None = None) -> None:
        self.manager = manager or LlamaCppManager()
        self._process: subprocess.Popen | None = None

    def start(
        self,
        model: Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        ctx_size: int = 4096,
        n_gpu_layers: int = -1,
        parallel: int = 4,
        flash_attention: bool = True,
        api_key: str | None = None,
    ) -> None:
        """Start llama-server as a subprocess."""
        self.manager.ensure_installed()
        binary = self.manager.get_binary("llama-server")

        cmd = [
            str(binary),
            "-m", str(model),
            "--host", host,
            "--port", str(port),
            "-c", str(ctx_size),
            "-ngl", str(n_gpu_layers),
            "--parallel", str(parallel),
        ]
        if flash_attention:
            cmd.append("--flash-attn")
        if api_key:
            cmd.extend(["--api-key", api_key])

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    def stop(self) -> None:
        """Gracefully stop the server."""
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None

    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None
```

### 8.4 Ollama Integration

```python
# src/forgeml/llamacpp/ollama.py

import subprocess
from pathlib import Path
from typing import Any

CHAT_TEMPLATES: dict[str, str] = {
    "llama3": """{{- if .System }}<|start_header_id|>system<|end_header_id|>
{{ .System }}<|eot_id|>{{- end }}
<|start_header_id|>user<|end_header_id|>
{{ .Prompt }}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
{{ .Response }}<|eot_id|>""",
    "chatml": """<|im_start|>system
{{ .System }}<|im_end|>
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ .Response }}<|im_end|>""",
    # ... additional templates
}

class OllamaModelfile:
    """Generate and manage Ollama Modelfiles."""

    def generate(
        self,
        model_path: Path,
        name: str,
        template: str = "auto",
        system: str | None = None,
        parameters: dict[str, Any] | None = None,
        license_text: str | None = None,
    ) -> str:
        """Generate a Modelfile string."""
        lines = [f'FROM {model_path}']

        if template != "auto" and template in CHAT_TEMPLATES:
            lines.append(f'TEMPLATE """{CHAT_TEMPLATES[template]}"""')

        if system:
            lines.append(f'SYSTEM """{system}"""')

        if parameters:
            for key, value in parameters.items():
                if isinstance(value, list):
                    for v in value:
                        lines.append(f"PARAMETER {key} {v}")
                else:
                    lines.append(f"PARAMETER {key} {value}")

        if license_text:
            lines.append(f'LICENSE """{license_text}"""')

        return "\n\n".join(lines)

    def write_modelfile(self, content: str, output: Path) -> Path:
        """Write Modelfile to disk."""
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content)
        return output

    def create_model(self, name: str, modelfile_path: Path) -> None:
        """Register model with Ollama: ollama create <name> -f <Modelfile>."""
        subprocess.run(
            ["ollama", "create", name, "-f", str(modelfile_path)],
            check=True,
        )
```

### 8.5 QuantType Enum

```python
# src/forgeml/llamacpp/types.py

from enum import Enum

class QuantType(str, Enum):
    """All supported GGUF quantization types."""
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    Q8_0 = "q8_0"
    Q6_K = "q6_k"
    Q5_K_M = "q5_k_m"
    Q5_K_S = "q5_k_s"
    Q5_0 = "q5_0"
    Q4_K_M = "q4_k_m"
    Q4_K_S = "q4_k_s"
    Q4_0 = "q4_0"
    Q3_K_M = "q3_k_m"
    Q3_K_S = "q3_k_s"
    Q2_K = "q2_k"
    IQ4_XS = "iq4_xs"
    IQ3_XXS = "iq3_xxs"
    IQ2_XS = "iq2_xs"
    IQ1_S = "iq1_s"

QUANT_INFO: dict[str, dict] = {
    "f32":     {"bits": 32.0, "quality": "lossless",      "speed": "slowest"},
    "f16":     {"bits": 16.0, "quality": "lossless",      "speed": "baseline"},
    "bf16":    {"bits": 16.0, "quality": "lossless",      "speed": "baseline"},
    "q8_0":    {"bits": 8.0,  "quality": "near-lossless", "speed": "fast"},
    "q6_k":    {"bits": 6.5,  "quality": "excellent",     "speed": "fast"},
    "q5_k_m":  {"bits": 5.5,  "quality": "very good",     "speed": "fast"},
    "q4_k_m":  {"bits": 4.5,  "quality": "good",          "speed": "very fast"},
    "q3_k_m":  {"bits": 3.5,  "quality": "acceptable",    "speed": "very fast"},
    "q2_k":    {"bits": 2.5,  "quality": "poor",          "speed": "fastest"},
    "iq4_xs":  {"bits": 4.25, "quality": "good",          "speed": "fast", "needs_imatrix": True},
    "iq3_xxs": {"bits": 3.06, "quality": "decent",        "speed": "fast", "needs_imatrix": True},
    "iq2_xs":  {"bits": 2.31, "quality": "low",           "speed": "fast", "needs_imatrix": True},
    "iq1_s":   {"bits": 1.56, "quality": "minimal",       "speed": "fastest", "needs_imatrix": True},
}
```

### 8.6 Cross-Platform Build Considerations

| Concern | Linux | macOS | Windows |
|---------|-------|-------|---------|
| **Git** | Pre-installed | Xcode CLI tools | Must verify `git` in PATH |
| **CMake** | `apt install cmake` | `brew install cmake` | Bundled with VS Build Tools |
| **Compiler** | gcc/g++ | Apple Clang | MSVC (cl.exe) via VS Build Tools |
| **CUDA** | nvidia-smi + CUDA toolkit | N/A | nvidia-smi + CUDA toolkit |
| **Metal** | N/A | Automatic (Xcode) | N/A |
| **Binary suffix** | None | None | `.exe` |
| **Build dir** | `build/bin/` | `build/bin/` | `build/bin/Release/` |
| **Python** | `python3` | `python3` | `python` or `py` |

The `LlamaCppManager` must handle all of these via `platform.system()` checks in `bin_dir()`, `get_binary()`, and `_cmake_flags_for_backend()`.

**Error handling strategy**: If CMake or a compiler is missing, raise a clear `BuildError` with platform-specific installation instructions.

---

## 9. Data Layer

### 9.1 Dataset Loading

```python
# src/forgeml/data/loader.py

from pathlib import Path
from typing import Any

from forgeml.utils.imports import require_import

def load_dataset(
    source: str,
    split: str = "train",
    max_samples: int | None = None,
    streaming: bool = False,
) -> Any:
    """
    Load a dataset from HuggingFace Hub or local path.
    Returns a HF Dataset object.
    """
    datasets = require_import("datasets")

    if Path(source).exists():
        # Local file or directory
        return _load_local(source, split, max_samples)
    else:
        # HuggingFace Hub
        ds = datasets.load_dataset(source, split=split, streaming=streaming)
        if max_samples and not streaming:
            ds = ds.select(range(min(max_samples, len(ds))))
        return ds

def _load_local(source: str, split: str, max_samples: int | None) -> Any:
    """Load from local JSONL, CSV, Parquet, or directory."""
    datasets = require_import("datasets")
    path = Path(source)

    ext_map = {
        ".jsonl": "json", ".json": "json",
        ".csv": "csv", ".tsv": "csv",
        ".parquet": "parquet",
        ".arrow": "arrow",
        ".txt": "text",
    }

    if path.is_file():
        fmt = ext_map.get(path.suffix.lower())
        if fmt is None:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        ds = datasets.load_dataset(fmt, data_files=str(path), split=split)
    elif path.is_dir():
        ds = datasets.load_dataset("arrow", data_dir=str(path), split=split)
    else:
        raise FileNotFoundError(f"Dataset not found: {source}")

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds
```

### 9.2 Format Auto-Detection

```python
# src/forgeml/data/formats.py

from typing import Any

# Known column patterns for format detection
FORMAT_SIGNATURES: dict[str, dict[str, list[str]]] = {
    "chatml": {
        "required": ["messages"],
        "message_keys": ["role", "content"],
    },
    "sharegpt": {
        "required": ["conversations"],
        "message_keys": ["from", "value"],
    },
    "alpaca": {
        "required": ["instruction", "output"],
        "optional": ["input"],
    },
    "openai": {
        "required": ["messages"],
        "message_keys": ["role", "content"],
    },
    "dpo_pairs": {
        "required": ["prompt", "chosen", "rejected"],
    },
    "raw": {
        "required": ["text"],
    },
}

def detect_format(dataset: Any) -> str:
    """Auto-detect dataset format from column names and structure."""
    columns = set(dataset.column_names)

    for fmt_name, sig in FORMAT_SIGNATURES.items():
        required = set(sig["required"])
        if required.issubset(columns):
            # Validate message structure for chat formats
            if "message_keys" in sig:
                sample = dataset[0][sig["required"][0]]
                if isinstance(sample, list) and len(sample) > 0:
                    msg_keys = set(sample[0].keys())
                    if set(sig["message_keys"]).issubset(msg_keys):
                        return fmt_name
            else:
                return fmt_name

    raise ValueError(
        f"Could not auto-detect format. Columns found: {sorted(columns)}. "
        f"Specify format explicitly in config."
    )
```

### 9.3 Text Processors

```python
# src/forgeml/data/processors.py

from typing import Any, Callable

def get_formatting_func(
    format_name: str,
    task_config: dict[str, Any],
) -> Callable[[dict], str]:
    """Return a formatting function that converts a dataset row to a training string."""
    formatters: dict[str, Callable] = {
        "chatml": _format_chatml,
        "sharegpt": _format_sharegpt,
        "alpaca": _format_alpaca,
        "raw": _format_raw,
    }
    if format_name not in formatters:
        raise ValueError(f"Unknown format: {format_name}")
    return formatters[format_name]

def _format_chatml(row: dict) -> str:
    """Format ChatML messages into a single training string."""
    parts = []
    for msg in row["messages"]:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(parts)

def _format_sharegpt(row: dict) -> str:
    """Format ShareGPT conversations."""
    role_map = {"human": "user", "gpt": "assistant", "system": "system"}
    parts = []
    for msg in row["conversations"]:
        role = role_map.get(msg["from"], msg["from"])
        parts.append(f"<|im_start|>{role}\n{msg['value']}<|im_end|>")
    return "\n".join(parts)

def _format_alpaca(row: dict) -> str:
    """Format Alpaca-style instruction/output."""
    instruction = row["instruction"]
    input_text = row.get("input", "")
    output = row["output"]

    if input_text:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output}"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

def _format_raw(row: dict) -> str:
    """Pass through raw text."""
    return row["text"]
```

---

## 10. Monitoring Integration

### 10.1 Tracker Protocol

```python
# src/forgeml/monitoring/tracker.py

from typing import Any, Protocol
from pathlib import Path

class ExperimentTracker(Protocol):
    """Protocol for experiment tracking backends."""

    def start_run(self, run_name: str, config: dict[str, Any]) -> str:
        """Start a tracking run. Returns run_id."""
        ...

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        ...

    def log_params(self, params: dict[str, Any]) -> None:
        ...

    def log_artifact(self, path: Path, name: str | None = None) -> None:
        ...

    def end_run(self) -> None:
        ...
```

### 10.2 MLflow Implementation

```python
# src/forgeml/monitoring/mlflow.py

from pathlib import Path
from typing import Any

from forgeml.utils.imports import require_import

class MLflowTracker:
    """MLflow experiment tracking integration."""

    def __init__(self, tracking_uri: str = "./mlruns", experiment_name: str = "forgeml") -> None:
        self.mlflow = require_import("mlflow")
        self.mlflow.set_tracking_uri(tracking_uri)
        self.mlflow.set_experiment(experiment_name)
        self._run = None

    def start_run(self, run_name: str, config: dict[str, Any]) -> str:
        self._run = self.mlflow.start_run(run_name=run_name)
        self.log_params(_flatten_dict(config))
        return self._run.info.run_id

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self.mlflow.log_metrics(metrics, step=step)

    def log_params(self, params: dict[str, Any]) -> None:
        # MLflow has a 100-param limit per call; batch if needed
        flat = {k: str(v) for k, v in params.items()}
        for i in range(0, len(flat), 100):
            batch = dict(list(flat.items())[i:i+100])
            self.mlflow.log_params(batch)

    def log_artifact(self, path: Path, name: str | None = None) -> None:
        self.mlflow.log_artifact(str(path))

    def end_run(self) -> None:
        if self._run:
            self.mlflow.end_run()
            self._run = None

def _flatten_dict(d: dict, prefix: str = "") -> dict[str, str]:
    """Flatten nested dict for MLflow params."""
    items: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, key))
        else:
            items[key] = str(v)
    return items
```

### 10.3 TensorBoard Implementation

```python
# src/forgeml/monitoring/tensorboard.py

from pathlib import Path
from typing import Any

from forgeml.utils.imports import require_import

class TensorBoardTracker:
    """TensorBoard logging integration."""

    def __init__(self, log_dir: str = "./runs") -> None:
        torch_utils = require_import("torch.utils.tensorboard")
        self._writer = torch_utils.SummaryWriter(log_dir=log_dir)
        self._run_id = ""

    def start_run(self, run_name: str, config: dict[str, Any]) -> str:
        import uuid
        self._run_id = str(uuid.uuid4())[:8]
        # Log config as text
        self._writer.add_text("config", str(config))
        return self._run_id

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        for key, value in metrics.items():
            self._writer.add_scalar(key, value, global_step=step)

    def log_params(self, params: dict[str, Any]) -> None:
        self._writer.add_text("params", str(params))

    def log_artifact(self, path: Path, name: str | None = None) -> None:
        pass  # TensorBoard does not natively track artifacts

    def end_run(self) -> None:
        self._writer.flush()
        self._writer.close()
```

### 10.4 Monitoring Callback (bridges training to tracking)

```python
# src/forgeml/monitoring/callbacks.py

from typing import Any
from forgeml.monitoring.tracker import ExperimentTracker

class MonitoringCallback:
    """Training callback that logs to experiment trackers."""

    def __init__(self, trackers: list[ExperimentTracker]) -> None:
        self.trackers = trackers

    def on_train_begin(self, config: dict[str, Any]) -> None:
        for t in self.trackers:
            t.start_run(run_name=config.get("_run_name", "forge-run"), config=config)

    def on_step(self, step: int, loss: float, lr: float) -> None:
        metrics = {"train/loss": loss, "train/lr": lr}
        for t in self.trackers:
            t.log_metrics(metrics, step=step)

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        for t in self.trackers:
            t.log_metrics(metrics, step=epoch)

    def on_train_end(self, result: Any) -> None:
        for t in self.trackers:
            t.end_run()
```

---

## 11. Hardware Detection

### 11.1 Detection Module

```python
# src/forgeml/hardware/detection.py

import os
import platform
import subprocess
from dataclasses import dataclass, field

@dataclass
class GPUInfo:
    name: str
    vram_gb: float
    driver_version: str
    cuda_version: str = ""
    index: int = 0

@dataclass
class HardwareInfo:
    platform: str            # Linux, Darwin, Windows
    cpu_count: int
    ram_gb: float
    gpus: list[GPUInfo] = field(default_factory=list)
    total_vram_gb: float = 0.0
    has_cuda: bool = False
    has_rocm: bool = False
    has_mps: bool = False

def detect_hardware() -> HardwareInfo:
    """Detect system hardware (CPU, RAM, GPU)."""
    import psutil  # lightweight, could add to core deps or handle absence

    info = HardwareInfo(
        platform=platform.system(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=_get_ram_gb(),
    )

    # NVIDIA GPU detection
    gpus = _detect_nvidia_gpus()
    if gpus:
        info.gpus = gpus
        info.total_vram_gb = sum(g.vram_gb for g in gpus)
        info.has_cuda = True

    # Apple Silicon detection
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        info.has_mps = True

    # ROCm detection
    if _check_rocm():
        info.has_rocm = True

    return info

def _detect_nvidia_gpus() -> list[GPUInfo]:
    """Parse nvidia-smi for GPU info."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return []

        gpus = []
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append(GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    vram_gb=float(parts[2]) / 1024,
                    driver_version=parts[3],
                ))
        return gpus
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []

def _get_ram_gb() -> float:
    """Get total system RAM in GB."""
    try:
        import psutil
        return psutil.virtual_memory().total / (1024**3)
    except ImportError:
        # Fallback for when psutil is not available
        if platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / (1024**2)
        return 0.0

def _check_rocm() -> bool:
    """Check if AMD ROCm is available."""
    try:
        result = subprocess.run(["rocm-smi"], capture_output=True, timeout=5)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
```

### 11.2 Hardware Recommendation Matrix

```python
# src/forgeml/hardware/matrix.py

from forgeml.hardware.detection import HardwareInfo

TASK_HARDWARE_MATRIX: dict[str, dict[str, dict]] = {
    "text/chat": {
        "8":  {"backend": "unsloth", "quant": "4bit", "model_max": "3B",  "seq": 1024},
        "16": {"backend": "unsloth", "quant": "4bit", "model_max": "7B",  "seq": 2048},
        "24": {"backend": "unsloth", "quant": "4bit", "model_max": "13B", "seq": 4096},
        "48": {"backend": "trl",     "quant": "4bit", "model_max": "34B", "seq": 4096},
        "80": {"backend": "trl",     "quant": "none", "model_max": "13B", "seq": 8192},
    },
    "text/instruction": {
        "8":  {"backend": "unsloth", "quant": "4bit", "model_max": "3B",  "seq": 1024},
        "16": {"backend": "unsloth", "quant": "4bit", "model_max": "7B",  "seq": 2048},
        "24": {"backend": "unsloth", "quant": "4bit", "model_max": "13B", "seq": 4096},
        "48": {"backend": "trl",     "quant": "4bit", "model_max": "34B", "seq": 4096},
    },
    "text/dpo": {
        "16": {"backend": "trl", "quant": "4bit", "model_max": "7B",  "seq": 1024},
        "24": {"backend": "trl", "quant": "4bit", "model_max": "7B",  "seq": 2048},
        "48": {"backend": "trl", "quant": "4bit", "model_max": "13B", "seq": 2048},
        "80": {"backend": "trl", "quant": "none", "model_max": "13B", "seq": 4096},
    },
}

def recommend(hardware: HardwareInfo, task_type: str) -> dict:
    """Return hardware-aware recommendation for a task type."""
    if task_type not in TASK_HARDWARE_MATRIX:
        return {"note": f"No recommendations available for {task_type}"}

    vram = hardware.total_vram_gb
    matrix = TASK_HARDWARE_MATRIX[task_type]

    # Find the best matching VRAM tier
    best_match = None
    for tier_str in sorted(matrix.keys(), key=int):
        tier_gb = int(tier_str)
        if vram >= tier_gb * 0.9:  # Allow 10% tolerance
            best_match = matrix[tier_str]

    if best_match is None:
        lowest = min(matrix.keys(), key=int)
        return {
            "warning": f"Insufficient VRAM ({vram:.1f} GB). Minimum {lowest} GB recommended.",
            **matrix[lowest],
        }

    return best_match
```

---

## 12. Data Flow Diagrams

### 12.1 Training Flow (`forge train llm`)

```
User: forge train llm --config chat.yaml --model meta-llama/Llama-3.1-8B
                                |
                                v
                    +---------------------+
                    |  CLI Layer (Typer)   |
                    |  cli/train.py        |
                    +---------------------+
                    | 1. Parse CLI args    |
                    | 2. Build overrides   |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Config Loader        |
                    | config/loader.py     |
                    +---------------------+
                    | 1. Load YAML         |
                    | 2. Merge overrides   |
                    | 3. Validate Pydantic |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Task Registry        |
                    | tasks/registry.py    |
                    +---------------------+
                    | Resolve task type    |
                    | -> backend name      |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Hardware Detection   |
                    | hardware/detection   |
                    +---------------------+
                    | Detect GPU/RAM       |
                    | Validate resources   |
                    | Warn if insufficient |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Backend Registry     |
                    | backends/registry.py |
                    +---------------------+
                    | Instantiate backend  |
                    | check_requirements() |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Data Layer           |
                    | data/loader.py       |
                    | data/formats.py      |
                    | data/processors.py   |
                    +---------------------+
                    | Load dataset (HF)    |
                    | Detect/apply format  |
                    | Validate columns     |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Monitoring Setup     |
                    | monitoring/          |
                    +---------------------+
                    | Init MLflow run      |
                    | Init TensorBoard     |
                    | Create callbacks     |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Backend.train()      |
                    | (Unsloth or TRL)     |
                    +---------------------+
                    | Load model + LoRA    |
                    | Tokenize dataset     |
                    | Training loop        |
                    | Progress callbacks   |
                    | Save checkpoints     |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Post-Training        |
                    +---------------------+
                    | Merge LoRA (opt)     |
                    | Log final metrics    |
                    | End monitoring run   |
                    | Return TrainResult   |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | Output               |
                    +---------------------+
                    | ./output/merged/     |
                    | ./mlruns/            |
                    | ./runs/ (TB)         |
                    +---------------------+
```

### 12.2 GGUF Conversion Flow (`forge convert gguf`)

```
User: forge convert gguf --model ./output/merged --type f16
                                |
                                v
                    +---------------------+
                    |  CLI Layer (Typer)   |
                    |  cli/convert.py      |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | LlamaCppManager      |
                    | llamacpp/manager.py  |
                    +---------------------+
                    | ensure_installed()   |
                    |  -> clone if missing |
                    |  -> detect backend   |
                    |  -> cmake build      |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | GGUFConverter        |
                    | llamacpp/converter.py|
                    +---------------------+
                    | convert_hf_to_gguf() |
                    |  -> run python       |
                    |     convert script   |
                    |  -> validate output  |
                    +----------+----------+
                               |
                               v
                    output: ./models/gguf/model-f16.gguf
```

### 12.3 Quantization Flow (`forge convert quantize`)

```
User: forge convert quantize --input model-f16.gguf --quant q4_k_m,q5_k_m --imatrix imatrix.dat
                                |
                                v
                    +---------------------+
                    |  CLI Layer (Typer)   |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | GGUFConverter        |
                    | batch_quantize()     |
                    +---------------------+
                    | For each quant type: |
                    |  -> llama-quantize   |
                    |     --imatrix        |
                    |  -> validate output  |
                    +----------+----------+
                               |
                               v
                    output: model-q4_k_m.gguf
                            model-q5_k_m.gguf
```

### 12.4 Serve Flow (`forge serve llamacpp`)

```
User: forge serve llamacpp --model model-q4_k_m.gguf --port 8080
                                |
                                v
                    +---------------------+
                    |  CLI Layer           |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | LlamaCppManager      |
                    | ensure_installed()   |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | LlamaCppServer       |
                    | llamacpp/server.py   |
                    +---------------------+
                    | Build command args   |
                    | Start subprocess     |
                    | llama-server         |
                    |   -m model.gguf      |
                    |   --host 0.0.0.0     |
                    |   --port 8080        |
                    | Stream stdout to     |
                    |   Rich console       |
                    | Handle SIGINT/SIGTERM|
                    +---------------------+
                               |
                               v
                    Server running at http://127.0.0.1:8080
                    (OpenAI-compatible API)
```

### 12.5 Ollama Registration Flow (`forge serve ollama`)

```
User: forge serve ollama --model model-q4_k_m.gguf --name my-model --auto-detect
                                |
                                v
                    +---------------------+
                    |  CLI Layer           |
                    +----------+----------+
                               |
                    +----------+----------+
                    | OllamaModelfile      |
                    | llamacpp/ollama.py   |
                    +---------------------+
                    | Read GGUF metadata   |
                    |   (chat template)    |
                    | Generate Modelfile   |
                    | Write to disk        |
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    | ollama create        |
                    | (subprocess)         |
                    +---------------------+
                    | ollama create        |
                    |   my-model           |
                    |   -f Modelfile       |
                    +----------+----------+
                               |
                               v
                    Model registered: ollama run my-model
```

---

## 13. Module Dependency Diagram

Internal module dependencies (arrow = "depends on"):

```
cli/
  |-- app.py -----> (typer, rich)
  |-- train.py ---> config/, tasks/, backends/, data/, monitoring/, hardware/
  |-- convert.py -> llamacpp/
  |-- serve.py ---> llamacpp/
  |-- chat.py ----> llamacpp/
  |-- hardware.py > hardware/
  |-- init.py ----> config/templates
  |-- console.py -> (rich)

config/
  |-- loader.py --> models.py, (pyyaml)
  |-- models.py --> (pydantic)
  |-- schema.py --> models.py
  |-- templates.py  (pure data, no deps)
  |-- defaults.py   (pure data, no deps)

tasks/
  |-- registry.py -> types.py
  |-- types.py      (stdlib only)
  |-- text.py -----> registry.py, types.py

backends/
  |-- registry.py -> base.py, utils/imports
  |-- base.py -----> result.py, tasks/types
  |-- result.py     (stdlib only)
  |-- unsloth.py --> base.py, utils/imports    (lazy: unsloth, torch, transformers)
  |-- trl.py ------> base.py, utils/imports    (lazy: trl, torch, transformers)
  |-- callbacks.py   (Protocol, no deps)

data/
  |-- loader.py ---> utils/imports             (lazy: datasets)
  |-- formats.py     (pure logic)
  |-- processors.py  (pure logic)
  |-- validation.py  (pure logic)

llamacpp/
  |-- manager.py --> utils/subprocess, utils/platform, (platformdirs)
  |-- converter.py > manager.py, utils/subprocess
  |-- server.py ---> manager.py
  |-- chat.py -----> manager.py
  |-- ollama.py      (subprocess, pathlib)
  |-- types.py       (enums, pure data)

hardware/
  |-- detection.py   (subprocess, platform)
  |-- matrix.py ---> detection.py
  |-- types.py       (dataclasses)

monitoring/
  |-- tracker.py     (Protocol)
  |-- mlflow.py ---> utils/imports             (lazy: mlflow)
  |-- tensorboard.py utils/imports             (lazy: torch.utils.tensorboard)
  |-- callbacks.py -> tracker.py

utils/
  |-- subprocess.py  (subprocess, stdlib)
  |-- imports.py     (importlib, stdlib)
  |-- paths.py       (pathlib, platformdirs)
  |-- platform.py    (platform, subprocess)
```

**Key design constraint**: No circular imports. The dependency graph is a DAG. `utils/` has zero internal deps. `tasks/` and `config/` are independent of each other. `backends/` depends on `tasks/` but not vice versa.

---

## 14. Type System and Validation

### 14.1 mypy Configuration

```toml
# pyproject.toml
[tool.mypy]
python_version = "3.10"
strict = true
warn_return_any = true
warn_unused_configs = true
warn_unreachable = true
disallow_untyped_defs = true
disallow_any_generics = true
check_untyped_defs = true
no_implicit_reexport = true

# Ignore missing stubs for ML libraries
[[tool.mypy.overrides]]
module = [
    "torch.*",
    "transformers.*",
    "datasets.*",
    "trl.*",
    "unsloth.*",
    "peft.*",
    "bitsandbytes.*",
    "accelerate.*",
    "mlflow.*",
    "psutil.*",
]
ignore_missing_imports = true
```

### 14.2 Runtime Validation Points

| Boundary | Validation | Method |
|----------|-----------|--------|
| Config load | YAML structure, types, ranges | Pydantic `model_validate` |
| Task type parse | Valid `modality/task` string | `TaskType.from_string()` raises `ValueError` |
| Backend resolve | Backend exists, deps installed | `BackendRegistry.get()` + `check_requirements()` |
| Dataset load | File exists, columns match format | `data/validation.py` + format detection |
| GGUF convert | Model path exists, output writable | Pre-check in `GGUFConverter` |
| CLI args | Path exists, valid enum values | Typer's built-in validation |

### 14.3 Exception Hierarchy

```python
# src/forgeml/exceptions.py

class ForgeMLError(Exception):
    """Base exception for all ForgeML errors."""

class ConfigError(ForgeMLError):
    """Configuration validation or loading error."""

class BackendError(ForgeMLError):
    """Backend initialization or training error."""

class BackendNotFoundError(BackendError):
    """Requested backend is not installed or not found."""

class DataError(ForgeMLError):
    """Dataset loading, format, or validation error."""

class BuildError(ForgeMLError):
    """llama.cpp build or compilation error."""

class ConversionError(ForgeMLError):
    """GGUF conversion or quantization error."""

class HardwareError(ForgeMLError):
    """Hardware detection or insufficient resources error."""
```

---

## 15. Unit Test Plan

### 15.1 Test File Structure

```
tests/
|-- __init__.py
|-- conftest.py                     # Shared fixtures
|
|-- test_cli/
|   |-- __init__.py
|   |-- test_app.py                 # Version, help, sub-commands exist
|   |-- test_train.py               # Train CLI arg parsing
|   |-- test_convert.py             # Convert CLI arg parsing
|   |-- test_serve.py               # Serve CLI arg parsing
|   |-- test_init.py                # Project init scaffolding
|   |-- test_hardware_cmd.py        # Hardware command output
|
|-- test_config/
|   |-- __init__.py
|   |-- test_models.py              # Pydantic model validation
|   |-- test_loader.py              # YAML loading, merging, overrides
|   |-- test_schema.py              # JSON Schema generation
|   |-- test_templates.py           # Template completeness
|
|-- test_tasks/
|   |-- __init__.py
|   |-- test_types.py               # TaskType parsing, Modality enum
|   |-- test_registry.py            # Task registry CRUD, resolution
|
|-- test_backends/
|   |-- __init__.py
|   |-- test_registry.py            # Backend registration, discovery
|   |-- test_result.py              # TrainResult dataclass
|   |-- test_unsloth.py             # Unsloth backend (mocked)
|   |-- test_trl.py                 # TRL backend (mocked)
|
|-- test_data/
|   |-- __init__.py
|   |-- test_formats.py             # Format auto-detection
|   |-- test_processors.py          # Text formatting functions
|   |-- test_loader.py              # Dataset loading
|   |-- test_validation.py          # Dataset validation
|
|-- test_llamacpp/
|   |-- __init__.py
|   |-- test_manager.py             # LlamaCppManager (mocked subprocess)
|   |-- test_converter.py           # GGUFConverter (mocked subprocess)
|   |-- test_server.py              # Server start/stop (mocked subprocess)
|   |-- test_ollama.py              # Modelfile generation
|   |-- test_types.py               # QuantType enum
|
|-- test_hardware/
|   |-- __init__.py
|   |-- test_detection.py           # Hardware detection (mocked nvidia-smi)
|   |-- test_matrix.py              # Recommendation logic
|
|-- test_monitoring/
|   |-- __init__.py
|   |-- test_mlflow.py              # MLflow tracker (mocked)
|   |-- test_tensorboard.py         # TensorBoard tracker (mocked)
|   |-- test_callbacks.py           # Monitoring callback dispatch
|
|-- test_utils/
|   |-- __init__.py
|   |-- test_imports.py             # Lazy import helpers
|   |-- test_subprocess.py          # Safe subprocess runner
|   |-- test_paths.py               # Path resolution
```

### 15.2 Key Test Cases

**Config System (high priority -- validates all user input)**:

```python
# tests/test_config/test_models.py

def test_valid_chat_config():
    """Full valid text/chat config parses without error."""
    config = ForgeConfig.model_validate({
        "task": {"type": "text/chat", "format": "chatml"},
        "model": {"base": "meta-llama/Llama-3.1-8B-Instruct"},
        "dataset": {"source": "my-org/conversations"},
    })
    assert config.task.type == "text/chat"
    assert config.training.backend == "auto"  # default

def test_invalid_task_type():
    """Invalid task type raises ValidationError."""
    with pytest.raises(ValidationError):
        ForgeConfig.model_validate({
            "task": {"type": "invalid/type"},
            "model": {"base": "some-model"},
            "dataset": {"source": "some-dataset"},
        })

def test_lora_rank_bounds():
    """LoRA rank must be 1-512."""
    with pytest.raises(ValidationError):
        LoRAConfig(rank=0)
    with pytest.raises(ValidationError):
        LoRAConfig(rank=1024)

def test_config_merge_priority():
    """CLI overrides take precedence over YAML values."""
    ...
```

**Task System**:

```python
# tests/test_tasks/test_types.py

def test_task_type_parsing():
    tt = TaskType.from_string("text/chat")
    assert tt.modality == Modality.TEXT
    assert tt.task == "chat"
    assert str(tt) == "text/chat"

def test_invalid_task_type_format():
    with pytest.raises(ValueError, match="Expected 'modality/task'"):
        TaskType.from_string("invalid")

def test_invalid_modality():
    with pytest.raises(ValueError):
        TaskType.from_string("nonexistent/chat")
```

**llama.cpp (mocked subprocess)**:

```python
# tests/test_llamacpp/test_manager.py

def test_cmake_flags_cuda():
    manager = LlamaCppManager()
    flags = manager._cmake_flags_for_backend("cuda")
    assert "-DGGML_CUDA=ON" in flags

def test_cmake_flags_cpu():
    manager = LlamaCppManager()
    flags = manager._cmake_flags_for_backend("cpu")
    assert flags == []

# tests/test_llamacpp/test_ollama.py

def test_modelfile_generation():
    gen = OllamaModelfile()
    content = gen.generate(
        model_path=Path("/models/model.gguf"),
        name="test",
        template="chatml",
        system="You are helpful.",
    )
    assert "FROM /models/model.gguf" in content
    assert "SYSTEM" in content
    assert "<|im_start|>" in content
```

**Data Formats**:

```python
# tests/test_data/test_formats.py

def test_detect_chatml():
    # Mock dataset with 'messages' column containing role/content dicts
    ...

def test_detect_alpaca():
    # Mock dataset with 'instruction' and 'output' columns
    ...

def test_ambiguous_format_raises():
    # Dataset with no matching signature
    ...
```

### 15.3 Test Coverage Targets

| Module | Target | Rationale |
|--------|--------|-----------|
| `config/` | >90% | All user input flows through here |
| `tasks/` | >95% | Pure logic, easy to test |
| `data/formats.py` | >90% | Format detection correctness is critical |
| `data/processors.py` | >90% | Formatting correctness is critical |
| `llamacpp/types.py` | 100% | Enum, pure data |
| `llamacpp/ollama.py` | >85% | Modelfile generation is string logic |
| `llamacpp/manager.py` | >75% | Subprocess mocking |
| `backends/` | >70% | Heavy mocking needed for ML libs |
| `hardware/` | >80% | Subprocess mocking |
| `cli/` | >70% | Typer CliRunner tests |
| `utils/` | >90% | Utility functions |

---

## 16. Performance Considerations

### 16.1 CLI Boot Time

**Target**: `forge --help` completes in <200ms.

**Strategy**:
- Zero ML imports at module load time. The `cli/` package only imports `typer`, `rich`, `pathlib`, `typing`.
- Backend imports happen lazily inside command handlers.
- Use `typer.Typer(lazy=True)` (available in Typer 0.12+) for sub-commands -- sub-command modules are only imported when invoked.
- Avoid importing `pydantic` at CLI level; defer to when config is actually loaded.

**Measurement**: Add a CI test that times `forge --help` and fails if >500ms.

### 16.2 Lazy Sub-Command Loading

```python
# Instead of importing all sub-commands at app definition time,
# register sub-apps lazily:

from forgeml.cli.app import app

# Each command module registers itself when imported.
# The app.py imports them at the bottom, but Typer's lazy mode
# defers the actual function loading until the command is invoked.
```

### 16.3 Subprocess Management

The `utils/subprocess.py` module provides:

```python
# src/forgeml/utils/subprocess.py

import subprocess
import sys
from typing import IO

from rich.console import Console
from rich.progress import Progress

def run_command(
    cmd: list[str],
    cwd: str | None = None,
    desc: str = "",
    capture: bool = False,
    timeout: int | None = None,
) -> subprocess.CompletedProcess:
    """
    Run a subprocess with Rich progress display.

    For long-running builds, streams stderr/stdout to console.
    For quick commands, captures and returns output.
    """
    console = Console()

    if desc:
        console.print(f"[bold blue]{desc}...[/]")

    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=capture,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        error_msg = result.stderr if capture else ""
        raise subprocess.CalledProcessError(
            result.returncode, cmd, output=result.stdout, stderr=error_msg
        )

    return result
```

**Key performance decisions**:
- `llama-quantize` runs can take minutes for large models. The subprocess output is streamed line-by-line to the Rich console so users see progress.
- `convert_hf_to_gguf.py` is run as a Python subprocess (not imported) to avoid dependency conflicts between ForgeML's environment and llama.cpp's requirements.
- CMake builds use `-j N` where N = cpu_count / 2 to leave resources for other tasks.

### 16.4 Memory Considerations

- **Dataset streaming**: For datasets >10GB, pass `streaming=True` to HF Datasets to avoid loading everything into RAM.
- **Model loading**: Backends should use `device_map="auto"` and quantization (`load_in_4bit`) by default to minimize VRAM.
- **GGUF conversion**: The `convert_hf_to_gguf.py` script loads the full model into RAM. For 70B models, this needs ~140GB RAM for f16. Document this clearly and add a pre-check.

---

## 17. Complexity Estimates

| Component | Files | Complexity | Effort (person-days) | Notes |
|-----------|-------|-----------|---------------------|-------|
| **CLI skeleton (Typer migration)** | 10 | M | 2-3 | Mechanical: replace Click with Typer, add sub-apps |
| **Config system (Pydantic)** | 5 | M | 3-4 | Pydantic models, loader, templates, JSON Schema |
| **Task type system** | 4 | S | 1-2 | Enums, registry, text task registrations |
| **Backend abstraction** | 6 | M | 2-3 | ABCs, registry, TrainResult, callbacks protocol |
| **Unsloth backend** | 1 | L | 4-5 | Integration with Unsloth API, error handling, LoRA merge |
| **TRL backend (SFT)** | 1 | L | 3-4 | SFTTrainer integration, tokenization pipeline |
| **TRL backend (DPO)** | 1 | L | 3-4 | DPOTrainer integration, paired data handling |
| **Data layer** | 4 | M | 3-4 | HF Datasets, format detection, formatters, validation |
| **LlamaCppManager** | 1 | L | 3-5 | Cross-platform clone/build, error handling, binary detection |
| **GGUFConverter** | 1 | M | 2-3 | Subprocess wrapping, batch quantize, imatrix |
| **llama.cpp server** | 1 | M | 1-2 | Subprocess lifecycle, signal handling |
| **llama.cpp chat** | 1 | M | 1-2 | Interactive subprocess, stdin/stdout piping |
| **Ollama integration** | 1 | S | 1-2 | Modelfile generation, template lookup, `ollama create` |
| **Hardware detection** | 3 | M | 2-3 | nvidia-smi parsing, ROCm/MPS detection, matrix |
| **MLflow monitoring** | 2 | S | 1-2 | Thin wrapper, param/metric logging |
| **TensorBoard monitoring** | 2 | S | 1 | Thin wrapper, SummaryWriter |
| **Monitoring callbacks** | 1 | S | 0.5 | Bridge between training and tracking |
| **Utils** | 4 | S | 1-2 | subprocess, imports, paths, platform |
| **Exception hierarchy** | 1 | S | 0.5 | Define classes |
| **Unit tests** | ~30 | M | 5-7 | Mocking, fixtures, full coverage targets |
| **pyproject.toml rewrite** | 1 | S | 0.5 | Dependencies, entry points |
| **forge init scaffolding** | 1 | S | 1-2 | Template YAML generation, directory creation |
| | | | | |
| **TOTAL** | ~55 | | **~40-55 person-days** | 4 weeks at ~2 devs |

### Complexity Key

- **S (Small)**: <100 lines, straightforward logic, minimal dependencies
- **M (Medium)**: 100-300 lines, moderate logic, 1-2 external integrations
- **L (Large)**: 300-600 lines, complex integration, error handling, cross-platform concerns
- **XL (Extra Large)**: 600+ lines, multiple subsystems (none in Phase 1)

---

## 18. Implementation Order

The recommended build order follows the dependency graph bottom-up. Each week builds on the previous.

### Week 1: Foundation

1. **Utils** (`utils/imports.py`, `utils/subprocess.py`, `utils/paths.py`, `utils/platform.py`)
2. **Exceptions** (`exceptions.py`, `constants.py`)
3. **Task types** (`tasks/types.py`, `tasks/registry.py`, `tasks/text.py`)
4. **Config models** (`config/models.py`, `config/defaults.py`, `config/templates.py`)
5. **Config loader** (`config/loader.py`, `config/schema.py`)
6. **pyproject.toml rewrite** (switch to Typer, add pydantic, reorganize extras)
7. **Unit tests** for all above

**Gate**: `forge --help` boots <200ms, config validation works, task types resolve.

### Week 2: CLI + Hardware + Data

1. **CLI skeleton** (`cli/app.py`, `cli/callbacks.py`, `cli/console.py`)
2. **CLI commands (stubs)** (`cli/train.py`, `cli/convert.py`, `cli/serve.py`, `cli/chat.py`, `cli/hardware.py`, `cli/init.py`)
3. **Hardware detection** (`hardware/detection.py`, `hardware/matrix.py`, `hardware/types.py`)
4. **Data layer** (`data/loader.py`, `data/formats.py`, `data/processors.py`, `data/validation.py`)
5. **forge init** (generate project directory + template YAML)
6. **forge hardware** (detect and display hardware, recommendations)
7. **Unit tests** for CLI, hardware, data

**Gate**: `forge init my-project --template text/chat` creates valid project. `forge hardware` shows GPU info. Data loading and format detection works for ChatML, Alpaca, ShareGPT.

### Week 3: Backends + Monitoring

1. **Backend abstraction** (`backends/base.py`, `backends/result.py`, `backends/callbacks.py`, `backends/registry.py`)
2. **Unsloth backend** (`backends/unsloth.py`) -- full SFT training
3. **TRL backend** (`backends/trl.py`) -- SFT + DPO training
4. **Monitoring** (`monitoring/tracker.py`, `monitoring/mlflow.py`, `monitoring/tensorboard.py`, `monitoring/callbacks.py`)
5. **Wire `forge train llm`** -- connect CLI to config to backend to monitoring
6. **Integration tests** with small models (TinyLlama, etc.)

**Gate**: `forge train llm --config chat.yaml` runs a complete training loop with Unsloth, logs to MLflow and TensorBoard, produces a merged model.

### Week 4: llama.cpp + Serving

1. **LlamaCppManager** (`llamacpp/manager.py`, `llamacpp/types.py`)
2. **GGUFConverter** (`llamacpp/converter.py`)
3. **llama.cpp server** (`llamacpp/server.py`)
4. **llama.cpp chat** (`llamacpp/chat.py`)
5. **Ollama integration** (`llamacpp/ollama.py`)
6. **Wire CLI commands**: `forge convert gguf`, `forge convert quantize`, `forge convert imatrix`, `forge serve llamacpp`, `forge serve ollama`, `forge chat`
7. **End-to-end tests**: train -> convert -> quantize -> serve -> chat

**Gate**: Full pipeline works: `forge train llm` -> `forge convert gguf` -> `forge convert quantize` -> `forge serve ollama` -> `forge chat`. Ollama model created and runnable.

---

## Appendix A: pyproject.toml (Phase 1 Target)

```toml
[build-system]
requires = ["setuptools>=68.0", "setuptools-scm>=8.0"]
build-backend = "setuptools.build_meta"

[project]
name = "forgeml"
version = "0.1.0"
description = "ForgeML -- Universal CLI ML & LLM Training Toolkit"
readme = "README.md"
license = "MIT"
requires-python = ">=3.10"
dependencies = [
    "typer[all]>=0.12",
    "rich>=13.0",
    "pyyaml>=6.0",
    "pydantic>=2.7",
    "platformdirs>=4.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "pytest-mock>=3.14",
    "ruff>=0.4",
    "mypy>=1.10",
    "types-PyYAML>=6.0",
]
llm = [
    "torch>=2.2",
    "transformers>=4.44",
    "datasets>=2.19",
    "accelerate>=0.33",
    "peft>=0.12",
    "bitsandbytes>=0.43",
    "trl>=0.9",
]
unsloth = [
    "forgeml[llm]",
    "unsloth>=2024.8",
]
monitoring = [
    "mlflow>=2.14",
    "tensorboard>=2.17",
]
all = [
    "forgeml[llm]",
    "forgeml[monitoring]",
]

[project.scripts]
forge = "forgeml.cli:run"
forgeml = "forgeml.cli:run"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
target-version = "py310"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W", "UP", "B", "SIM", "TCH"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short"

[tool.mypy]
python_version = "3.10"
strict = true
warn_return_any = true
warn_unused_configs = true
warn_unreachable = true

[[tool.mypy.overrides]]
module = [
    "torch.*", "transformers.*", "datasets.*", "trl.*",
    "unsloth.*", "peft.*", "bitsandbytes.*", "accelerate.*",
    "mlflow.*", "psutil.*",
]
ignore_missing_imports = true
```

---

## Appendix B: Template Config Files to Ship

### configs/templates/text-chat.yaml

```yaml
# ForgeML -- Text/Chat Fine-Tuning Template
# Usage: forge train llm --config configs/templates/text-chat.yaml

task:
  type: "text/chat"
  format: "chatml"
  template:
    system: "You are a helpful assistant."

model:
  base: "meta-llama/Llama-3.1-8B-Instruct"

dataset:
  source: "HuggingFaceH4/ultrachat_200k"
  split: "train_sft"
  validation_split: 0.05

training:
  backend: "unsloth"
  method: "sft"
  lora:
    enabled: true
    rank: 32
    alpha: 64
    dropout: 0.05
    target_modules: "auto"
  quantization: "4bit"
  epochs: 3
  batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  lr_scheduler: "cosine"
  warmup_ratio: 0.03
  max_seq_length: 4096
  optimizer: "adamw_8bit"
  gradient_checkpointing: true
  mixed_precision: "bf16"
  seed: 42

output:
  dir: "./output"
  merge_lora: true

monitoring:
  enabled: true
  backend: "mlflow"
```

### configs/templates/text-dpo.yaml

```yaml
# ForgeML -- Text/DPO Fine-Tuning Template

task:
  type: "text/dpo"
  format: "dpo_pairs"
  template:
    columns:
      prompt: "prompt"
      chosen: "chosen"
      rejected: "rejected"

model:
  base: "mistralai/Mistral-7B-Instruct-v0.3"

dataset:
  source: "argilla/ultrafeedback-binarized-preferences-cleaned"
  split: "train"
  validation_split: 0.05

training:
  backend: "trl"
  method: "dpo"
  dpo:
    beta: 0.1
    loss_type: "sigmoid"
  lora:
    enabled: true
    rank: 16
    alpha: 32
    dropout: 0.05
  quantization: "4bit"
  epochs: 1
  batch_size: 2
  gradient_accumulation_steps: 8
  learning_rate: 5e-5
  max_seq_length: 2048
  seed: 42

output:
  dir: "./output"
  merge_lora: true
```

---

## Appendix C: Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Unsloth API changes between versions | Medium | High | Pin version range, wrap with adapter, test in CI |
| llama.cpp build fails on user's system (missing compiler/CMake) | High | Medium | Clear error messages with platform-specific install instructions; pre-built binary fallback (future) |
| CUDA version mismatch between torch and llama.cpp | Medium | High | Detect CUDA version before build; warn user; document compatible combinations |
| Windows path issues (spaces, long paths) | Medium | Low | Quote all paths, use `pathlib` everywhere, test on Windows CI |
| Pydantic v2 breaking changes in future releases | Low | Medium | Pin `>=2.7,<3.0` |
| bitsandbytes does not support Windows natively | High (Windows) | Medium | Document WSL2 recommendation; graceful fallback to `quantization: "none"` with warning |
| User runs out of VRAM mid-training | High | Medium | `estimate_resources()` pre-check; `forge hardware` recommendation; OOM error handler with suggestions |
| TRL/Unsloth version conflicts | Medium | Medium | Test dependency matrix in CI; pin compatible ranges |
