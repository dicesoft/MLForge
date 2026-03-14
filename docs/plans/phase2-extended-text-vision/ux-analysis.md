# Phase 2 UX Analysis -- Extended Text + Vision

## 1. Executive Summary

This document analyzes the CLI interaction design, config file UX, error handling, and progressive disclosure patterns needed for ForgeML Phase 2. The analysis is grounded in exhaustive review of the Phase 1 codebase and the v2 design doc. Phase 2 adds significant surface area: new text task types (RLHF/PPO/KTO/ORPO, completion, code, embedding, retrieval), a new `forge train vision` command tree, new `forge eval` commands, `forge publish hf`, and ONNX export. The guiding principle is: **Phase 2 features must feel like natural extensions of Phase 1, not bolted-on additions.**

---

## 2. Current Phase 1 Patterns (Baseline)

### 2.1 CLI Structure

```
forge [global-opts] <group> <subcommand> [options]
```

Phase 1 groups and subcommands:
- `forge train llm` -- single training entry point for all text/* tasks
- `forge convert gguf | quantize` -- conversion subcommands
- `forge serve llamacpp | ollama` -- serving subcommands
- `forge chat` -- standalone command (no subcommand)
- `forge hardware` -- standalone command
- `forge init <name>` -- standalone command
- `forge tensorboard` -- standalone command

Global options: `--version`, `--verbose`, `--quiet`, `--no-color`

### 2.2 Config UX

- Single YAML file (`forge.yaml`) is the canonical input
- `task.type` field dispatches to the correct backend/data pipeline
- Config is validated through Pydantic v2 with `extra="forbid"` (catches typos)
- Layered merging: task-type defaults -> YAML file -> CLI overrides
- Errors show exact field path + message (e.g., `training -> learning_rate: value must be positive`)

### 2.3 Established Interaction Patterns

| Pattern | Implementation |
|---------|---------------|
| Pre-flight summary table | Rich Table showing config before training starts |
| Confirmation prompt | `typer.confirm("Start training?")` with `--yes/-y` bypass |
| Next steps guidance | Printed after every successful operation |
| Hardware detection | Auto-detect GPU, warn on CPU-only, block on incompatible configs |
| Error exit codes | Distinct codes per error class (2=config, 3=backend, 5=hardware, 6=llamacpp) |
| Progress display | Rich progress bars for data processing, live table for training |
| Interactive init | beaupy select menus for template/backend, typer.prompt for values |
| Console helpers | `success()`, `error()`, `warning()`, `info()` with Unicode symbols |

### 2.4 Backend Pattern

- Abstract base class (`BaseBackend` / `LLMBackend`)
- Registry with auto-discovery at import time
- `check_requirements()` before use
- `get_for_task()` auto-selects best available backend for a task type
- Priority ordering: unsloth > trl (for text tasks)

### 2.5 Task Registry Pattern

- `TaskInfo` dataclass with `task_type`, `description`, `default_backend`, `supported_formats`
- Module-level registration in `tasks/text.py`
- `Modality` enum: TEXT, VISION, AUDIO, MULTIMODAL
- `TaskType` frozen dataclass with `modality/subtask` string format

---

## 3. Phase 2 CLI Command Design

### 3.1 New Commands Overview

```
TRAINING:
  forge train llm   --config forge.yaml          # Existing (Phase 1)
  forge train vision --config forge.yaml          # NEW: Vision training

EVALUATION:
  forge eval llm    --config forge.yaml           # NEW: LLM benchmarks
  forge eval gguf-perplexity --model m.gguf       # NEW: GGUF perplexity
  forge eval gguf-compare    --models dir/        # NEW: Compare quant levels
  forge eval gguf-benchmark  --model m.gguf       # NEW: Inference speed

PUBLISHING:
  forge publish hf  --model ./output [--gguf]     # NEW: Push to HF Hub

CONVERSION:
  forge convert onnx --model ./output             # NEW: ONNX export
```

### 3.2 `forge train llm` -- Extended Text Tasks

Phase 1 already routes all `text/*` tasks through `forge train llm`. Phase 2 adds new text task types (RLHF, KTO, ORPO, code, embedding, retrieval) and these should continue routing through `forge train llm` -- **no new subcommand needed**. The task type in the YAML config drives the dispatch.

**Rationale**: Adding `forge train rlhf` or `forge train embedding` as separate subcommands would fragment the CLI. The config-driven approach keeps `forge train llm --config forge.yaml` as the single entry point for all text work. Users only change `task.type` in their YAML.

**UX Impact**: Zero learning curve for users who already know Phase 1 -- they just need a different config template.

### 3.3 `forge train vision` -- New Subcommand

Vision tasks require a separate subcommand because:
- Different hardware constraints (often smaller models, different VRAM profiles)
- Different data pipelines (image files vs. text datasets)
- Different output formats (no GGUF, ONNX instead)
- Different "next steps" guidance

```python
@train_app.command("vision")
def train_vision(
    config: str | None = typer.Option(None, "--config", "-c", ...),
    yes: bool = typer.Option(False, "--yes", "-y", ...),
    quiet: bool = typer.Option(False, "--quiet", "-q", ...),
    log_file: str | None = typer.Option(None, "--log-file", "-l", ...),
    tensorboard_auto: bool = typer.Option(False, "--tensorboard-auto", "-t", ...),
) -> None:
```

**Consistency**: Same option flags as `forge train llm`. Same pre-flight summary table, confirmation prompt, next-steps guidance, and error handling patterns. The function body should mirror `train_llm()` structure.

**Next Steps Adaptation**: After vision training, show:
```
Next steps:
  forge convert onnx --model ./output
  forge convert coreml --model ./output    (if macOS)
  forge convert tflite --model ./output
```

### 3.4 `forge eval` Command Group

This is an entirely new Typer group. Design considerations:

```python
eval_app = typer.Typer(
    name="eval",
    help="Evaluate and benchmark models.",
    no_args_is_help=True,
)
```

#### 3.4.1 `forge eval llm`

Wraps lm-eval-harness. Config-driven (reads from YAML or CLI args).

```python
@eval_app.command("llm")
def eval_llm(
    model: str = typer.Option(..., "--model", "-m", help="HF model path or name."),
    tasks: str = typer.Option(..., "--tasks", "-t", help="Comma-separated eval tasks."),
    num_fewshot: int = typer.Option(0, "--num-fewshot", "-n", ...),
    batch_size: int = typer.Option(1, "--batch-size", "-b", ...),
    output: str | None = typer.Option(None, "--output", "-o", ...),
    device: str = typer.Option("auto", "--device", ...),
) -> None:
```

**Progressive disclosure**: Minimal required args are `--model` and `--tasks`. Advanced users can tune batch size, few-shot count, device placement. The `--tasks` option should accept well-known task groups (e.g., "mmlu", "hellaswag", "arc") and print available tasks via `forge eval llm --list-tasks`.

#### 3.4.2 `forge eval gguf-perplexity`

```python
@eval_app.command("gguf-perplexity")
def eval_gguf_perplexity(
    model: str = typer.Option(..., "--model", "-m", help="Path to GGUF file."),
    dataset: str = typer.Option("wikitext-2-raw-v1", "--dataset", "-d", ...),
    ctx_size: int = typer.Option(512, "--ctx-size", ...),
    stride: int = typer.Option(256, "--stride", ...),
) -> None:
```

#### 3.4.3 `forge eval gguf-compare`

```python
@eval_app.command("gguf-compare")
def eval_gguf_compare(
    models: str = typer.Option(..., "--models", help="Directory with GGUF files or comma-separated paths."),
    dataset: str = typer.Option("wikitext-2-raw-v1", "--dataset", "-d", ...),
) -> None:
```

**Output UX**: Rich table comparing perplexity, file size, and speed across quant levels. This is a "showcase" command that demonstrates ForgeML's value, so spend extra effort on the table formatting.

#### 3.4.4 `forge eval gguf-benchmark`

```python
@eval_app.command("gguf-benchmark")
def eval_gguf_benchmark(
    model: str = typer.Option(..., "--model", "-m", ...),
    prompt: str = typer.Option("The meaning of life is", "--prompt", ...),
    n_tokens: int = typer.Option(128, "--n-tokens", "-n", ...),
    gpu_layers: int = typer.Option(-1, "--gpu-layers", "-ngl", ...),
) -> None:
```

### 3.5 `forge publish hf` -- HuggingFace Hub Publishing

```python
publish_app = typer.Typer(
    name="publish",
    help="Publish models to model hubs.",
    no_args_is_help=True,
)

@publish_app.command("hf")
def publish_hf(
    model: str = typer.Option(..., "--model", "-m", help="Path to model directory."),
    repo_id: str = typer.Option(..., "--repo-id", "-r", help="HF repo ID (user/model-name)."),
    private: bool = typer.Option(False, "--private", help="Create a private repository."),
    gguf: bool = typer.Option(False, "--gguf", help="Also upload GGUF files from output dir."),
    commit_message: str = typer.Option("Upload model via ForgeML", "--message", ...),
) -> None:
```

**Auth UX**: Check `HF_TOKEN` env var first. If missing, print actionable error:
```
Error: HF_TOKEN not set. Login with: huggingface-cli login
  or set: export HF_TOKEN=hf_...
```

**Confirmation**: Always confirm before publishing (show repo name, visibility, file count/size).

### 3.6 `forge convert onnx` -- ONNX Export

```python
@convert_app.command("onnx")
def convert_onnx(
    model: str = typer.Option(..., "--model", "-m", help="Path to model directory."),
    output: str | None = typer.Option(None, "--output", "-o", ...),
    opset: int = typer.Option(17, "--opset", ...),
    task: str = typer.Option("auto", "--task", help="Model task (auto-detected from config)."),
    optimize: bool = typer.Option(True, "--optimize/--no-optimize", ...),
) -> None:
```

---

## 4. Config File UX for New Task Types

### 4.1 Config Model Extensions

The current `ForgeConfig` model needs expansion. Key decisions:

#### 4.1.1 Backend Validator Extension

Current validator in `ForgeConfig`:
```python
valid = {"auto", "unsloth", "trl"}
```

Phase 2 needs:
```python
valid = {"auto", "unsloth", "trl", "sentence-transformers", "timm", "ultralytics", "diffusers", "transformers"}
```

**Recommendation**: Rather than a static set, derive valid backends from the backend registry. This makes the system extensible without changing the config model.

```python
@field_validator("backend")
@classmethod
def validate_backend(cls, v: str) -> str:
    from forgeml.backends.registry import _REGISTRY
    valid = {"auto"} | set(_REGISTRY.keys())
    if v not in valid:
        raise ValueError(f"Invalid backend '{v}'. Must be one of: {', '.join(sorted(valid))}")
    return v
```

#### 4.1.2 Training Config: Method Field

The design doc shows a `method` field under `training` (e.g., `method: "sft"`, `method: "dpo"`, `method: "lora"`). Phase 1 infers method from the task type. Phase 2 needs an explicit `method` field because some task types support multiple methods:
- `text/chat` can use `sft` or `rlhf`
- `vision/generation` can use `lora`, `dreambooth`, or `textual_inversion`

**Recommendation**: Add `method: str = "auto"` to `TrainingConfig`. When `"auto"`, infer from task type (backward compatible). When explicit, validate against the backend's supported methods.

#### 4.1.3 New Config Sections

Phase 2 introduces task-specific config sections that don't fit current models:

| Section | Task Types | Fields |
|---------|-----------|--------|
| `dpo` | text/dpo, text/kto, text/orpo | `beta`, `loss_type`, `reference_free`, `label_smoothing` |
| `preprocessing` | vision/*, text/code | `image_size`, `augmentation`, `max_seq_length`, `normalize_indentation` |
| `early_stopping` | vision/classification | `patience`, `metric` |
| `matryoshka` | text/embedding | `dimensions` |
| `evaluation` | all | `metric`, `tasks` |
| `export` | all | list of `{format, quant, path}` |

**Recommendation**: Use a **polymorphic config approach**:

1. Keep the core `ForgeConfig` fields stable (task, model, training, dataset, output, monitoring)
2. Allow `extra="allow"` on `TrainingConfig` (or a new `method_config` section) for method-specific params
3. Add an `evaluation` section to `ForgeConfig` (optional, for eval-related configs)
4. Add an `export` list to `OutputConfig` for multi-format export

This avoids a combinatorial explosion of config models while keeping Pydantic validation on the core fields.

#### 4.1.4 Dataset Config: Vision Support

Current `DatasetConfig` expects text paths. Vision tasks need:
- `source` field (directory path or HF dataset name)
- `validation_split: float` (auto-split for vision datasets)
- No `format` field for imagefolder datasets (auto-detected from directory structure)

**Recommendation**: Add `validation_split: float | None = None` and `source: str | None = None` to `DatasetConfig` as aliases. Rename semantics: `path` for local files, `name` for HF datasets, `source` as a universal alias that auto-detects.

### 4.2 Sample Configs for New Task Types

Phase 2 needs these new templates and samples:

**Templates** (in `configs/templates/`):
- `text-rlhf.yaml` -- RLHF/PPO training
- `text-kto.yaml` -- KTO training
- `text-orpo.yaml` -- ORPO training
- `text-completion.yaml` -- Continued pretraining
- `text-code.yaml` -- Code finetuning
- `text-embedding.yaml` -- Embedding model training
- `vision-classification.yaml` -- Image classification
- `vision-object-detection.yaml` -- YOLO object detection
- `vision-generation.yaml` -- Stable Diffusion LoRA

**Samples** (in `configs/samples/`):
- `qwen-coder-code.yaml` -- Code model with Qwen2.5-Coder
- `bge-embedding.yaml` -- BGE embedding model
- `vit-imagenet.yaml` -- ViT classification
- `yolov8-detection.yaml` -- YOLOv8 custom detection
- `sdxl-lora.yaml` -- SDXL LoRA DreamBooth

### 4.3 Template Structure Convention

Every template/sample YAML should follow this header convention (already established in Phase 1):

```yaml
# ForgeML -- <Display Title>
# Task: <task/type> -- <One-line description of what this does>
```

This enables the `forge init` interactive menu to extract descriptions for display.

---

## 5. Error Messages and User Guidance

### 5.1 Current Error Pattern Quality

Phase 1 error messages are generally excellent:
- `ConfigError` messages include the exact field path and what was expected
- Missing dependencies give install commands (`pip install 'forgeml[trl]'`)
- Network errors distinguish gated dataset access from general failures
- CUDA mismatch gives the exact `pip install` fix command

### 5.2 Phase 2 Error Scenarios

| Scenario | Recommended Error Message |
|----------|--------------------------|
| Missing sentence-transformers | `Backend 'sentence-transformers' not available. Install: pip install 'forgeml[embeddings]'` |
| Missing ultralytics | `Backend 'ultralytics' not available. Install: pip install 'forgeml[vision]'` |
| Missing diffusers | `Backend 'diffusers' not available. Install: pip install 'forgeml[diffusion]'` |
| Invalid vision task + LLM backend | `Task 'vision/classification' requires a vision backend (timm, ultralytics, transformers), not 'unsloth'.` |
| ONNX export without onnx | `ONNX export requires the 'optimum' package. Install: pip install 'forgeml[onnx]'` |
| HF publish without token | `HF_TOKEN not set. Login: huggingface-cli login` |
| lm-eval-harness not installed | `LLM evaluation requires lm-eval. Install: pip install 'forgeml[eval]'` |
| Wrong image directory structure | `Dataset at './data' does not follow ImageFolder structure. Expected subdirectories for each class (e.g., data/cats/, data/dogs/).` |
| No GGUF files for compare | `No .gguf files found in './models/'. Run 'forge convert quantize' first.` |
| RLHF without reward model | `RLHF training requires a reward_model in config. Add: training.rlhf.reward_model: <model_name>` |

### 5.3 Dependency Groups

Phase 2 should define clear pip extra groups:

```toml
[project.optional-dependencies]
trl = ["trl>=0.29", "peft", "bitsandbytes"]
unsloth = ["unsloth"]
embeddings = ["sentence-transformers>=3.0"]
vision = ["timm", "ultralytics", "albumentations"]
diffusion = ["diffusers", "accelerate", "peft"]
eval = ["lm-eval>=0.4"]
onnx = ["optimum[onnxruntime]"]
hub = ["huggingface-hub>=0.20"]
all = ["forgeml[trl,unsloth,embeddings,vision,diffusion,eval,onnx,hub]"]
```

### 5.4 Error Guidance: Task-Backend Compatibility Matrix

When a user specifies an incompatible task/backend combo, show a helpful compatibility table:

```
Error: Backend 'unsloth' does not support task 'vision/classification'.

Compatible backends for vision/classification:
  timm           pip install 'forgeml[vision]'
  transformers   pip install transformers
  ultralytics    pip install 'forgeml[vision]'

Compatible tasks for unsloth:
  text/chat, text/instruction, text/completion, text/code
```

---

## 6. Progressive Disclosure of Complex Options

### 6.1 Principle

ForgeML's config system already supports progressive disclosure through layered defaults. Phase 2 extends this by ensuring that:

1. **Minimal configs work out of the box** -- only `task.type` and `model.name` are required
2. **Smart defaults per task type** -- RLHF beta=0.1, ORPO alpha=0.1, vision augmentation=standard
3. **Expert knobs exist but are hidden** -- matryoshka dimensions, DPO loss type, augmentation fine-tuning

### 6.2 Minimal Config Examples

A user starting with vision classification should only need:

```yaml
task:
  type: vision/classification

model:
  name: google/vit-base-patch16-224-in21k

dataset:
  path: ./data/my-images
```

Everything else (image_size, augmentation, batch_size, epochs, early_stopping) gets smart defaults from `_TASK_DEFAULTS["vision/classification"]`.

Similarly, for embedding training:

```yaml
task:
  type: text/embedding

model:
  name: BAAI/bge-base-en-v1.5

dataset:
  name: my-org/search-pairs
  format: triplet
```

### 6.3 Config Complexity Levels

| Level | What the user provides | What ForgeML fills in |
|-------|----------------------|----------------------|
| Beginner | task.type, model.name, dataset.path | Everything else (backend, hyperparams, augmentation, output) |
| Intermediate | + training.epochs, training.batch_size, lora.rank | Remaining hyperparams |
| Expert | Full config with method-specific params (dpo.beta, matryoshka.dimensions, augmentation details) | Nothing, user has full control |

### 6.4 `forge init` Interactive Extension

Phase 2 must extend the init menu to include new templates:

```
Select a template:
  text/chat           -- Conversational chat fine-tuning
  text/instruction    -- Instruction following
  text/dpo            -- Direct Preference Optimization
  text/rlhf           -- Reinforcement Learning from Human Feedback
  text/kto            -- Kahneman-Tversky Optimization
  text/orpo           -- Odds Ratio Preference Optimization
  text/completion     -- Continued pretraining
  text/code           -- Code generation fine-tuning
  text/embedding      -- Sentence/document embeddings
  --- Vision ---
  vision/classification    -- Image classification (ViT)
  vision/object_detection  -- Object detection (YOLO)
  vision/generation        -- Image generation (LoRA/DreamBooth)
  --- Samples ---
  tinyllama-alpaca     -- Quick TinyLlama instruction test
  qwen-coder          -- Code model with Qwen2.5-Coder
  ...
```

**Grouping**: Use section separators to visually distinguish text tasks, vision tasks, and samples. This prevents the menu from becoming overwhelming as task types grow.

**Backend prompt adaptation**: When a vision task is selected, the backend menu should show vision-relevant backends:
```
Select a backend:
  auto          -- Auto-detect best available (Recommended)
  timm          -- timm (ViT, EfficientNet, ResNet)
  transformers  -- HuggingFace Transformers
  ultralytics   -- Ultralytics (YOLO)
```

---

## 7. Consistency Analysis

### 7.1 Cross-Cutting Concerns

| Concern | Phase 1 Pattern | Phase 2 Recommendation |
|---------|----------------|----------------------|
| Confirmation prompt | `typer.confirm("Start training?")` | Same for train vision, publish hf. NOT needed for eval (read-only). |
| Next steps | Hardcoded in CLI command | Centralize in a `next_steps()` helper that dispatches on task modality |
| Rich summary table | Built inline in `_show_training_summary()` | Extract to shared `show_summary(config, hw, cuda_diag)` that adapts columns to task type |
| CTRL+C handling | Signal handler in train_llm | Extract to `@contextmanager training_interrupt_handler()` |
| Quiet mode | Per-command env var setup | Extract to shared `setup_quiet_mode()` called at top of all training commands |
| Output dir resolution | `Path(v).resolve()` in Pydantic | Same for all new commands |

### 7.2 Naming Consistency

**Options that must use the same flag names across commands:**

| Flag | Short | Used in |
|------|-------|---------|
| `--config` | `-c` | train llm, train vision |
| `--model` | `-m` | convert gguf, serve, chat, eval *, publish hf |
| `--output` | `-o` | convert gguf, convert onnx, eval llm, publish hf (no, uses --repo-id) |
| `--yes` | `-y` | train llm, train vision, publish hf |
| `--quiet` | `-q` | train llm, train vision |
| `--quant` | `-q` | **CONFLICT** -- quantize uses `-q` for quant type |

**Resolution**: The `--quiet` short flag `-q` conflicts with `--quant -q` on convert quantize. Phase 1 already has this potential issue since they are on different commands. Keep as-is since Typer scopes short flags per command.

### 7.3 Command Symmetry

The eval commands should mirror train command patterns:
- `forge eval llm` mirrors `forge train llm` (config-driven)
- GGUF eval commands mirror convert commands (direct options, no YAML needed)

---

## 8. Help Text and Documentation Patterns

### 8.1 Docstring Convention

Phase 1 uses this pattern for Typer command docstrings:

```python
"""Short one-line description.

Longer explanation that appears in --help output. Mentions special
behaviors, related commands, or prerequisites.
"""
```

Phase 2 must maintain this. Specific recommendations for new commands:

```python
# forge train vision
"""Train a vision model using the specified configuration.

Supports image classification (ViT, timm), object detection (YOLO),
and image generation (Stable Diffusion LoRA/DreamBooth). The task type
is specified in the YAML config file.
"""

# forge eval llm
"""Evaluate an LLM using lm-eval-harness benchmarks.

Runs standard benchmarks (MMLU, HellaSwag, ARC, etc.) and reports results
as a formatted table. Use --list-tasks to see available benchmark suites.
"""

# forge publish hf
"""Push a model to HuggingFace Hub.

Uploads model weights, tokenizer, and optionally GGUF quantized files.
Requires HF_TOKEN to be set (via huggingface-cli login or environment variable).
"""
```

### 8.2 Option Help Text Style

Phase 1 style: concise, starts with uppercase, ends without period, mentions defaults inline.

```python
help="Path to training config YAML (default: forge.yaml)."  # Phase 1 style
```

Keep this exact convention for all new options.

---

## 9. Suggested Tests

### 9.1 Unit Tests

**Config validation tests** (`tests/unit/test_config.py`):
- Test new task types validate correctly: `vision/classification`, `text/embedding`, `text/code`, `text/rlhf`, `text/kto`, `text/orpo`
- Test expanded backend validator accepts new backends
- Test method field: `TrainingConfig(method="sft")`, `TrainingConfig(method="dpo")`, `TrainingConfig(method="auto")`
- Test extra fields are allowed in training config for method-specific params (or test new sections)
- Test minimal vision config loads with correct defaults
- Test minimal embedding config loads with correct defaults

**Task registry tests** (`tests/unit/test_tasks.py`):
- Test new task types register correctly
- Test `vision/*` tasks have correct modality
- Test `get_task("text/rlhf")` returns expected backend/formats
- Test `get_task("vision/classification")` returns expected backend/formats
- Test `list_tasks()` includes all Phase 2 tasks sorted

**Data format tests** (`tests/unit/test_data.py`):
- Test new data formats: `code_alpaca`, `triplet`, `scored_pair`, `imagefolder`, `yolo_txt`, `dreambooth`
- Test required columns for each new format
- Test validation for vision datasets (image directory structure)

**Backend registry tests** (`tests/unit/test_backends.py`):
- Test new backends register correctly (sentence-transformers, timm, ultralytics, diffusers)
- Test `get_for_task("vision/classification")` returns timm or transformers
- Test `get_for_task("text/embedding")` returns sentence-transformers
- Test task-backend compatibility validation

### 9.2 CLI Tests

**Help and navigation tests** (`tests/unit/test_cli.py`):
- `forge train vision --help` exits 0, shows "vision" in output
- `forge eval --help` exits 0, shows subcommands
- `forge eval llm --help` exits 0, shows `--model` and `--tasks`
- `forge eval gguf-perplexity --help` exits 0
- `forge eval gguf-compare --help` exits 0
- `forge eval gguf-benchmark --help` exits 0
- `forge publish --help` exits 0
- `forge publish hf --help` exits 0, shows `--repo-id`
- `forge convert onnx --help` exits 0

**Init command extension tests**:
- `forge init proj --template vision/classification --no-interactive` creates correct YAML
- `forge init proj --template text/embedding --no-interactive` creates correct YAML
- `forge init proj --template text/code --no-interactive` creates correct YAML
- `forge init proj --template text/rlhf --no-interactive` creates correct YAML

**Train vision error tests**:
- Missing config file exits with code 2
- Invalid YAML exits with code 2 (same as train llm)
- Valid config shows summary table before prompting

**Publish hf error tests**:
- Missing HF_TOKEN shows actionable error
- Non-existent model path exits with error
- Missing --repo-id shows help

### 9.3 Integration Tests

**End-to-end config loading**:
- Load every new template YAML and verify it parses into valid ForgeConfig
- Load every new sample YAML and verify it parses into valid ForgeConfig

**Cross-modality validation**:
- Vision task type + unsloth backend -> error (incompatible)
- Text task type + ultralytics backend -> error (incompatible)
- text/embedding + sentence-transformers -> success

---

## 10. Key Recommendations Summary

1. **Route all text/* tasks through `forge train llm`**. Do not create separate subcommands for RLHF, KTO, ORPO, embedding, etc. The config YAML's `task.type` drives dispatch.

2. **Create `forge train vision` as a new sibling to `forge train llm`**. Mirror the same CLI flags, confirmation flow, and summary table pattern.

3. **Create `forge eval` as a new command group** with `llm`, `gguf-perplexity`, `gguf-compare`, and `gguf-benchmark` subcommands. The `llm` subcommand is config-driven; the `gguf-*` subcommands are option-driven (matching the convert pattern).

4. **Create `forge publish hf` as a new command group**. Always require confirmation before publishing. Give clear auth guidance.

5. **Extend backend validation dynamically** from the registry rather than a static set.

6. **Add `method` field to `TrainingConfig`** with `"auto"` default for backward compatibility.

7. **Extend `forge init` interactive menu** with grouped sections (Text, Vision, Samples) and modality-adaptive backend prompts.

8. **Define clear pip extra groups** (`[vision]`, `[embeddings]`, `[diffusion]`, `[eval]`, `[onnx]`, `[hub]`) so error messages can give exact install commands.

9. **Extract shared patterns** (summary table, quiet mode setup, CTRL+C handler, next-steps) into reusable helpers to prevent code duplication between `train llm` and `train vision`.

10. **Every new template/sample YAML** should follow the header convention (`# ForgeML -- Title`) for init menu discoverability.

---

## 11. Risk Areas

- **Config model expansion**: Adding `extra="allow"` for method-specific params trades strict validation for flexibility. Typos in method-specific fields will not be caught. Mitigate with per-method Pydantic sub-models validated at runtime.
- **Backend priority for `auto`**: The current priority list `["unsloth", "trl"]` is text-specific. Need a modality-aware priority system.
- **Init menu scaling**: With 12+ templates, the menu may become overwhelming. Mitigate with grouped sections and consider a `--filter` option (e.g., `forge init proj --filter vision`).
- **GGUF eval commands depend on llama.cpp binaries**: Same installation UX as convert commands. Reuse the `--install-llamacpp` pattern.
