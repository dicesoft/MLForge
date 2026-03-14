# Phase 3 UX Analysis: Audio, Multimodal, and Classical ML

## Executive Summary

Phase 3 introduces three fundamentally different modalities (audio, multimodal, classical ML) plus cross-cutting concerns (data pipelines, hyperparameter search, pipeline runner). The UX challenge is integrating these into ForgeML's existing patterns without fragmenting the user experience or overwhelming newcomers.

**Key findings from the existing codebase:**

1. **The `modality/subtask` taxonomy works well** -- the existing `TaskType` system (`types.py:29-75`) already defines `Modality` enums for `AUDIO` and `MULTIMODAL`, and the `TaskConfig` validator accepts any `modality/subtask` format. Phase 3 modalities plug in cleanly.

2. **The `forge train <modality>` pattern is established** -- `train llm` and `train vision` follow identical structural patterns (config load -> backend resolve -> hardware detect -> summary display -> confirm -> data load -> train -> next steps). New `train audio`, `train multimodal`, and `train ml` commands should replicate this exact pattern.

3. **Classical ML is the true UX outlier** -- it has no GPU requirements, no LoRA, no sequence length, uses CSV/Parquet instead of HuggingFace datasets, and produces scikit-learn/XGBoost models instead of PyTorch checkpoints. This requires the most careful config schema design.

4. **The data pipeline commands (`forge data augment/validate/version`) are additive** -- they extend the existing `data_app` Typer group without disrupting `forge data prepare`.

5. **`forge run` is a new top-level command** -- the pipeline runner is a fundamentally new concept (multi-step orchestration with dependencies) that needs its own Typer sub-app.

**Priority recommendations:**
- P0: Keep the `forge train <modality>` pattern absolutely consistent
- P0: Classical ML config must not require GPU/LoRA/seq_length fields
- P1: Error messages must guide users to exact `pip install 'forgeml[extra]'` commands
- P1: `forge init` templates for all new modalities
- P2: Progressive disclosure -- default configs should "just work" with sensible defaults
- P2: Pipeline runner UX (YAML-based, dependency graph, clear progress)

---

## 1. CLI Command Design

### 1.1 New Training Commands

The existing pattern from `src/forgeml/cli/train.py` establishes the contract: each training command is a sub-command of the `train_app` Typer group, with these standard options:

```
--config / -c      Path to YAML config
--yes / -y         Skip confirmation
--quiet / -q       Suppress warnings
--log-file / -l    JSONL training logs
--tensorboard-auto / -t   Auto-launch TensorBoard
```

**Recommendation:** New commands must follow this exact signature.

#### `forge train audio`

```python
@train_app.command("audio")
def train_audio(
    config, yes, quiet, log_file, tensorboard_auto
) -> None:
    """Train an audio model (ASR, TTS, or classification)."""
```

- Task types: `audio/asr`, `audio/tts`, `audio/classification`
- Validates `task_type.startswith("audio/")`, mirroring `train_vision`'s guard at line 375-382
- Additional audio-specific validation: warn if sample rate is non-standard (not 16000 for Whisper)
- Next steps helper: `show_audio_next_steps()` suggesting `forge eval audio` and `forge publish hf`

#### `forge train multimodal`

```python
@train_app.command("multimodal")
def train_multimodal(
    config, yes, quiet, log_file, tensorboard_auto
) -> None:
    """Train a multimodal model (VLM finetuning)."""
```

- Task types: `multimodal/vlm`
- Validates `task_type.startswith("multimodal/")`
- Next steps should include `forge convert gguf-vision` for GGUF+mmproj export

#### `forge train ml`

```python
@train_app.command("ml")
def train_ml(
    config, yes, quiet, log_file=None
) -> None:
    """Train a classical ML model (classification, regression, time series)."""
```

- Task types: `tabular/classification`, `tabular/regression`, `tabular/time_series`
- **No `--tensorboard-auto` option** -- classical ML doesn't use TensorBoard
- **No CUDA/GPU detection block** -- classical ML runs on CPU
- **No LoRA section** in the training summary
- The training summary table should show ML-specific info: algorithm, number of features, cross-validation strategy
- Next steps: `forge eval ml`, `forge convert onnx`

**Design decision: `tabular` vs `ml` modality name.**
The design doc uses `tabular/time_series` in config but `forge train ml` on the CLI. Recommendation: keep `ml` as the CLI subcommand name (shorter, more intuitive) but use `tabular` as the modality in `task.type` to maintain consistency with the `modality/subtask` convention. Users type `forge train ml` but write `task.type: "tabular/classification"`. This mirrors how users type `forge train llm` but write `task.type: "text/chat"`.

### 1.2 New Evaluation Commands

Following the pattern in `src/forgeml/cli/eval.py`:

#### `forge eval audio`

```python
@eval_app.command("audio")
def eval_audio(
    model: str,          # --model / -m
    metric: str = "wer", # --metric  (wer, cer, bleu for TTS)
    dataset: str = None, # --dataset / -d
    split: str = "test", # --split
) -> None:
    """Evaluate an audio model (WER for ASR, MOS for TTS)."""
```

- Output: Rich table with WER/CER breakdown per language/subset
- For ASR: show sample transcriptions with reference vs hypothesis

#### `forge eval ml`

```python
@eval_app.command("ml")
def eval_ml(
    model: str,              # --model / -m
    data: str,               # --data / -d  (CSV/Parquet path)
    metrics: str = "auto",   # --metrics  (accuracy,f1,auc,rmse,mae)
    target: str = None,      # --target  (target column name)
) -> None:
    """Evaluate a classical ML model on test data."""
```

- Auto-detect classification vs regression from the model type
- Output: Rich table with metrics + optional confusion matrix

### 1.3 New Data Pipeline Commands

Extending `data_app` from `src/forgeml/cli/data.py`:

#### `forge data augment`

```python
@data_app.command("augment")
def data_augment(
    config: str = None,   # --config / -c
    input_dir: str,       # --input / -i
    output_dir: str,      # --output / -o
    factor: int = 2,      # --factor (augmentation multiplier)
) -> None:
    """Apply data augmentation to a dataset."""
```

- Auto-detect modality from config or file types in input_dir
- Vision: Albumentations, Audio: audiomentations, Text: nlpaug
- Show progress bar with sample count

#### `forge data validate`

```python
@data_app.command("validate")
def data_validate(
    config: str = None,   # --config / -c
    data: str = None,     # --data / -d (override config dataset path)
    fix: bool = False,    # --fix (auto-fix issues like corrupt images)
) -> None:
    """Validate dataset quality using Cleanlab."""
```

- Output: Rich table with data quality scores
- Show top-N problematic samples
- Suggest fixes (remove duplicates, fix labels, etc.)

#### `forge data version`

```python
@data_app.command("version")
def data_version(
    message: str,         # commit message
    data: str = "./data", # --data / -d
) -> None:
    """Version a dataset with DVC."""
```

- Wraps DVC init + add + commit
- Shows diff summary (files added/changed/removed)

### 1.4 Pipeline Runner

New top-level command:

```python
# In app.py create_app():
from forgeml.cli.run import run_app
app.add_typer(run_app, name="run")
```

#### `forge run`

```python
@run_app.command()
def run_pipeline(
    pipeline: str = typer.Argument(...),  # pipeline.yaml path
    step: str = None,     # --step (run only a specific step)
    resume: bool = False, # --resume (skip completed steps)
    dry_run: bool = False,# --dry-run (show plan without executing)
    yes: bool = False,    # --yes / -y
) -> None:
    """Run a multi-step ML pipeline."""
```

- `--dry-run` shows the dependency graph as a Rich tree/table
- Progress: shows step-by-step status with timing
- Resume: tracks step completion in `.forgeml/pipeline-state.json`
- Conditional steps (`when:` clause) shown with their condition status

### 1.5 Hyperparameter Search

Not a standalone command -- integrates into existing `forge train` commands via config:

```yaml
training:
  # ... normal training params ...

search:
  engine: optuna
  n_trials: 50
  metric: eval_loss
  direction: minimize
  parameters:
    learning_rate:
      type: float
      low: 1e-5
      high: 1e-3
      log: true
    batch_size:
      type: categorical
      choices: [4, 8, 16]
```

The `forge train` commands detect `search:` in config and switch to Optuna mode automatically. This avoids a new command while being discoverable through templates.

### 1.6 Command Hierarchy Summary

```
forge
  train
    llm          (existing)
    vision       (existing)
    audio        (new Phase 3)
    multimodal   (new Phase 3)
    ml           (new Phase 3)
  eval
    llm          (existing)
    gguf-*       (existing)
    audio        (new Phase 3)
    ml           (new Phase 3)
  data
    prepare      (existing)
    augment      (new Phase 3)
    validate     (new Phase 3)
    version      (new Phase 3)
  convert
    gguf         (existing)
    quantize     (existing)
    onnx         (existing)
    gguf-vision  (new Phase 3 -- for VLM model + mmproj)
  run            (new Phase 3 -- pipeline runner)
  serve          (existing)
  chat           (existing)
  publish        (existing)
  hardware       (existing)
  init           (existing, updated with new templates)
  tensorboard    (existing)
```

---

## 2. Config Schema UX

### 2.1 Audio Config

Audio training introduces several domain-specific parameters that do not exist in text/vision configs. These should be placed under the existing schema with minimal new top-level keys.

```yaml
# forge.yaml -- audio/asr example
task:
  type: "audio/asr"

model:
  name: "openai/whisper-large-v3"
  language: "ar"         # new: language code (audio-specific)
  task_type: "transcribe" # new: transcribe | translate (Whisper-specific)

dataset:
  name: "mozilla-foundation/common_voice_16_1"
  format: "common_voice"
  split: "train"
  columns:
    audio: "audio"
    transcript: "sentence"
    subset: "ar"

training:
  epochs: 5
  batch_size: 8
  learning_rate: 1e-5
  # Audio-specific fields added to TrainingConfig:
  sample_rate: 16000
  max_duration_seconds: 30
  min_duration_seconds: 0.5

# Optional: audio augmentation
augmentation:
  noise: true
  speed_perturb: [0.9, 1.1]
  volume_perturb: [-6, 6]

output:
  dir: "./output/whisper-ar"

evaluation:
  metric: "wer"
```

**Schema changes needed in `config/models.py`:**

- `ModelConfig`: add optional `language: str | None` and `task_type: str | None` fields
- `TrainingConfig`: add optional `sample_rate: int | None`, `max_duration_seconds: float | None`, `min_duration_seconds: float | None`
- New `AugmentationConfig` model (optional top-level key) -- or nest under `dataset.augmentation` to keep it closer to the data it affects
- `DatasetConfig` already has `extra="allow"` which provides forward-compatibility, but explicit fields are better for validation and discoverability

**Recommendation:** Add audio-specific fields to `TrainingConfig` as optional fields (defaulting to None). The backend validates them at runtime. This follows the existing pattern where `image_size` is an optional field on `TrainingConfig` used only by vision backends.

### 2.2 Multimodal Config

```yaml
task:
  type: "multimodal/vlm"

model:
  name: "llava-hf/llava-v1.6-mistral-7b-hf"
  freeze_vision: true   # already exists in ModelConfig

dataset:
  name: "my-org/product-images-qa"
  format: "llava"
  columns:
    image: "image"
    conversations: "conversations"

lora:
  rank: 32
  target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]

training:
  epochs: 3
  batch_size: 2
  learning_rate: 2e-5
  image_size: 336       # already exists
  max_seq_length: 2048  # already exists

output:
  dir: "./output/vlm"
```

**This mostly works with the existing schema.** The `freeze_vision` field already exists on `ModelConfig`. VLM training is conceptually similar to text LoRA training with image inputs, so the config overlap is high. The main new element is the dataset format (`llava`) and the `gguf-vision` export pathway.

### 2.3 Classical ML Config

This is the biggest departure from the existing schema pattern. Classical ML configs:
- Do NOT need: `lora`, `max_seq_length`, `gradient_accumulation_steps`, `warmup_steps`, `quantization`, `llamacpp`, `ollama`
- DO need: target column, feature columns, algorithm-specific hyperparameters, cross-validation settings

```yaml
task:
  type: "tabular/classification"

model:
  name: "xgboost"       # algorithm name, not HF model ID
  # Algorithm-specific params passed through:
  n_estimators: 100
  max_depth: 6
  learning_rate: 0.1

dataset:
  path: "./data/sales.csv"
  format: "csv"          # csv | parquet | excel
  columns:
    target: "churn"
    features: ["age", "tenure", "monthly_charges", "total_charges"]
    # If features not specified, use all columns except target
  split: "train"
  val_split: 0.2

training:
  method: "classification"  # classification | regression | time_series
  epochs: 1               # not meaningful for tree models, but 1 is fine as default
  cross_validation:
    method: "stratified_kfold"  # kfold | stratified_kfold | temporal
    folds: 5

evaluation:
  metrics: ["accuracy", "f1", "auc", "confusion_matrix"]

output:
  dir: "./output/xgb-churn"

# search:  # Optuna integration
#   engine: optuna
#   n_trials: 50
```

**Schema challenge:** The `ForgeConfig` root model has `extra="forbid"` (line 359), meaning unknown top-level keys cause validation errors. Classical ML configs include keys like `cross_validation` and `search` that don't exist yet.

**Recommendation:** Rather than switching to `extra="allow"` (which loses validation benefits), add optional fields:
- Add `search: SearchConfig | None = None` to `ForgeConfig`
- Add `cross_validation` fields to `TrainingConfig` as optional
- `ModelConfig` already allows `name` which can hold algorithm names
- Classical ML model-specific hyperparameters can go under `model` using `extra="allow"` on `ModelConfig` (it currently uses `extra="forbid"` -- this would need to change, or a separate `model_params: dict` field should be added)

**Better alternative:** Add a `model_params: dict[str, Any] | None = None` field to `ModelConfig` for algorithm-specific hyperparameters. This avoids opening up `ModelConfig` to arbitrary keys while still supporting sklearn/XGBoost params.

### 2.4 Config Defaults for New Task Types

Extending `src/forgeml/config/defaults.py`'s `_TASK_DEFAULTS`:

```python
_TASK_DEFAULTS = {
    # ... existing entries ...

    # Audio
    "audio/asr": {
        "dataset": {"format": "common_voice"},
        "training": {
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 1e-5,
            "sample_rate": 16000,
            "max_duration_seconds": 30,
        },
        "lora": {"enabled": False},
    },
    "audio/tts": {
        "dataset": {"format": "ljspeech"},
        "training": {
            "epochs": 10,
            "batch_size": 4,
            "learning_rate": 1e-4,
            "sample_rate": 22050,
        },
        "lora": {"enabled": False},
    },
    "audio/classification": {
        "dataset": {"format": "audio_folder"},
        "training": {
            "epochs": 20,
            "batch_size": 16,
            "learning_rate": 5e-5,
            "sample_rate": 16000,
        },
        "lora": {"enabled": False},
    },

    # Multimodal
    "multimodal/vlm": {
        "dataset": {"format": "llava"},
        "training": {
            "epochs": 3,
            "batch_size": 2,
            "learning_rate": 2e-5,
            "image_size": 336,
        },
    },

    # Classical ML / Tabular
    "tabular/classification": {
        "dataset": {"format": "csv"},
        "training": {
            "epochs": 1,
            "batch_size": 0,  # not applicable
        },
        "lora": {"enabled": False},
    },
    "tabular/regression": {
        "dataset": {"format": "csv"},
        "training": {
            "epochs": 1,
            "batch_size": 0,
        },
        "lora": {"enabled": False},
    },
    "tabular/time_series": {
        "dataset": {"format": "csv"},
        "training": {
            "epochs": 1,
            "batch_size": 0,
        },
        "lora": {"enabled": False},
    },
}
```

### 2.5 Config Validation UX

The existing Pydantic validation flow in `config/loader.py` provides excellent error messages. For Phase 3, the key additions:

- **Modality-specific field validation:** Audio configs without `sample_rate` should get a clear warning (not error) suggesting the default will be used
- **Classical ML guard rails:** If a `tabular/*` task has `lora.enabled: true` or `quantization: 4bit`, emit a clear error: "LoRA and quantization are not applicable to classical ML tasks"
- **Cross-field validation:** If `task.type` is `audio/asr` but `model.name` doesn't look like a Whisper model, emit a warning (not error) -- user may have a custom model

---

## 3. Template and Scaffolding

### 3.1 New `forge init` Templates

The `VALID_TEMPLATES` tuple in `src/forgeml/cli/init_cmd.py:19-36` needs to be extended:

```python
VALID_TEMPLATES = (
    # Text Training (existing)
    "text/chat",
    "text/instruction",
    "text/completion",
    "text/code",
    # Text Alignment (existing)
    "text/dpo",
    "text/rlhf",
    "text/kto",
    "text/orpo",
    # Embeddings (existing)
    "text/embedding",
    # Vision Training (existing)
    "vision/classification",
    "vision/object_detection",
    "vision/generation",
    # Audio Training (new Phase 3)
    "audio/asr",
    "audio/tts",
    "audio/classification",
    # Multimodal (new Phase 3)
    "multimodal/vlm",
    # Classical ML (new Phase 3)
    "tabular/classification",
    "tabular/regression",
    "tabular/time_series",
)
```

### 3.2 Template File Map

Add to `_TEMPLATE_FILE_MAP`:

```python
_TEMPLATE_FILE_MAP = {
    # ... existing entries ...
    "audio/asr": "audio-asr",
    "audio/tts": "audio-tts",
    "audio/classification": "audio-classification",
    "multimodal/vlm": "multimodal-vlm",
    "tabular/classification": "tabular-classification",
    "tabular/regression": "tabular-regression",
    "tabular/time_series": "tabular-time-series",
}
```

### 3.3 Interactive Prompt Updates

The `_prompt_template()` function in `init_cmd.py:297-363` groups templates by category. Add new sections:

```
--- Audio Training ---
audio/asr              -- Speech recognition (Whisper)
audio/tts              -- Text-to-speech (Coqui TTS)
audio/classification   -- Audio classification

--- Multimodal ---
multimodal/vlm         -- Vision-language model (LLaVA)

--- Classical ML ---
tabular/classification -- Tabular classification (XGBoost/LightGBM/CatBoost)
tabular/regression     -- Tabular regression
tabular/time_series    -- Time series forecasting (Prophet)
```

### 3.4 Model Name Defaults

Add to `_prompt_model_name()` defaults:

```python
defaults = {
    # ... existing ...
    "audio/asr": "openai/whisper-large-v3",
    "audio/tts": "tts_models/en/ljspeech/tacotron2-DDC",
    "audio/classification": "facebook/wav2vec2-base",
    "multimodal/vlm": "llava-hf/llava-v1.6-mistral-7b-hf",
    "tabular/classification": "xgboost",
    "tabular/regression": "xgboost",
    "tabular/time_series": "prophet",
}
```

### 3.5 Dataset Path Defaults

Update `_prompt_dataset_path()`:

```python
if template.startswith("vision/"):
    default = "./data/images"
elif template.startswith("audio/"):
    default = "./data/audio"
elif template.startswith("tabular/"):
    default = "./data/train.csv"
else:
    default = "./data/train.jsonl"
```

### 3.6 Backend Prompt Updates

Update `_prompt_backend()` to show modality-appropriate backends:

```python
if template.startswith("audio/"):
    backend_map = {
        "audio/asr": [
            ("auto", "Auto-detect (Recommended)"),
            ("whisper", "HF Whisper fine-tuning"),
        ],
        "audio/tts": [
            ("auto", "Auto-detect (Recommended)"),
            ("coqui", "Coqui TTS training"),
        ],
        "audio/classification": [
            ("auto", "Auto-detect (Recommended)"),
            ("audio-classification", "HF Audio classification"),
        ],
    }
elif template.startswith("tabular/"):
    entries = [
        ("auto", "Auto-detect (Recommended)"),
        ("xgboost", "XGBoost"),
        ("lightgbm", "LightGBM"),
        ("catboost", "CatBoost"),
        ("sklearn", "scikit-learn"),
        ("prophet", "Prophet (time series only)"),
    ]
elif template.startswith("multimodal/"):
    entries = [
        ("auto", "Auto-detect (Recommended)"),
        ("transformers", "HF Transformers (VLM training)"),
    ]
```

### 3.7 Train Command Detection

Update `init_command()` next-steps to determine the correct `forge train` subcommand:

```python
# Current (line 778-782):
_is_vision = _task_type.startswith("vision/")
train_cmd = "vision" if _is_vision else "llm"

# Updated:
if _task_type.startswith("vision/"):
    train_cmd = "vision"
elif _task_type.startswith("audio/"):
    train_cmd = "audio"
elif _task_type.startswith("multimodal/"):
    train_cmd = "multimodal"
elif _task_type.startswith("tabular/"):
    train_cmd = "ml"
else:
    train_cmd = "llm"
```

### 3.8 Epoch Defaults for New Modalities

Update `_prompt_epochs()`:

```python
audio_epoch_defaults = {
    "audio/asr": 5,
    "audio/tts": 10,
    "audio/classification": 20,
}
tabular_epoch_defaults = {
    "tabular/classification": 1,
    "tabular/regression": 1,
    "tabular/time_series": 1,
}
```

---

## 4. Output and Reporting

### 4.1 Training Summary Table

The existing `show_training_summary()` in `_helpers.py:40-99` shows a fixed set of fields. For Phase 3, it needs modality-aware sections:

**Audio training summary should show:**
- Model, Language, Task (transcribe/translate)
- Sample Rate, Duration Range
- Dataset info
- Training hyperparameters (no LoRA, no seq length)

**Classical ML training summary should show:**
- Algorithm (XGBoost/LightGBM/etc.)
- Target column, Feature count
- Cross-validation strategy
- No GPU/CUDA detection (skip entirely)
- No LoRA, no quantization, no seq length

**Recommendation:** Make `show_training_summary()` accept an optional `modality` parameter, and conditionally show/hide rows:

```python
# Don't show these for tabular tasks:
if modality != "tabular":
    table.add_row("Quantization", ...)
    table.add_row("Max Seq Length", ...)

# Show these only for audio tasks:
if modality == "audio":
    table.add_row("Language", config.model.language or "auto")
    table.add_row("Sample Rate", str(config.training.sample_rate))
```

### 4.2 Next Steps Helpers

Add modality-specific next steps (extending the pattern from `_helpers.py:137-165`):

```python
def show_audio_next_steps(model_path: str, task_type: str, ...) -> None:
    info("Next steps:")
    if "asr" in task_type:
        info(f"  forge eval audio --model {model_path} --metric wer")
    info(f"  forge publish hf --model {model_path}")

def show_ml_next_steps(model_path: str, ...) -> None:
    info("Next steps:")
    info(f"  forge eval ml --model {model_path} --data ./data/test.csv")
    info(f"  forge convert onnx --model {model_path}")

def show_multimodal_next_steps(model_path: str, ...) -> None:
    info("Next steps:")
    info(f"  forge convert gguf-vision --model {model_path}")
    info(f"  forge publish hf --model {model_path}")
```

### 4.3 Evaluation Output

**Audio evaluation (WER):**
```
+-------------------+--------+
| Metric            | Value  |
+-------------------+--------+
| Word Error Rate   | 12.3%  |
| Character Error R | 4.7%   |
| Substitutions     | 8.1%   |
| Insertions        | 2.4%   |
| Deletions         | 1.8%   |
| Samples Evaluated | 2,620  |
| Duration          | 45.3s  |
+-------------------+--------+
```

**Classical ML evaluation:**
```
+-------------------+-----------+
| Metric            | Value     |
+-------------------+-----------+
| Accuracy          | 0.9234    |
| Precision         | 0.9156    |
| Recall            | 0.9312    |
| F1 Score          | 0.9233    |
| AUC-ROC           | 0.9671    |
| Cross-Val Mean    | 0.9198    |
| Cross-Val Std     | 0.0045    |
+-------------------+-----------+

Confusion Matrix:
              Predicted
              No     Yes
Actual No    856      23
       Yes    44     577
```

### 4.4 Pipeline Runner Output

```
Pipeline: complete-llm-pipeline (7 steps)

Step                Status      Duration
----                ------      --------
prepare-data        completed   12.3s
train-model         running...  --
evaluate-hf         pending     --
convert-f16         pending     (depends on: train-model)
batch-quantize      pending     (depends on: convert-f16)
benchmark-quants    pending     (depends on: batch-quantize)
publish-hf          pending     (depends on: evaluate-hf, benchmark-quants)
```

Use Rich Live display to update step status in real-time.

---

## 5. Error Handling UX

### 5.1 Missing Dependency Errors

The existing pattern from `backends/registry.py:109-123` provides install hints per task. Extend for Phase 3:

```python
_hints: dict[str, str] = {
    # Existing
    "vision/classification": "pip install 'forgeml[vision]'",
    "vision/object_detection": "pip install 'forgeml[ultralytics]'",
    "vision/generation": "pip install 'forgeml[diffusion]'",
    "text/embedding": "pip install 'forgeml[embeddings]'",
    # New Phase 3
    "audio/asr": "pip install 'forgeml[audio]'",
    "audio/tts": "pip install 'forgeml[audio-tts]'",
    "audio/classification": "pip install 'forgeml[audio]'",
    "multimodal/vlm": "pip install 'forgeml[multimodal]'",
    "tabular/classification": "pip install 'forgeml[ml]'",
    "tabular/regression": "pip install 'forgeml[ml]'",
    "tabular/time_series": "pip install 'forgeml[ml-timeseries]'",
}
```

### 5.2 New Exception Types

Extend `src/forgeml/exceptions.py`:

```python
class AudioError(ForgeError):
    """Audio processing error (sample rate mismatch, corrupt audio)."""
    exit_code: int = 11

class PipelineError(ForgeError):
    """Pipeline execution error (step failed, dependency issue)."""
    exit_code: int = 12

class DataPipelineError(ForgeError):
    """Data pipeline error (augmentation, validation, versioning)."""
    exit_code: int = 13

class SearchError(ForgeError):
    """Hyperparameter search error (Optuna trial failure)."""
    exit_code: int = 14
```

### 5.3 Error Message Patterns

Follow the existing pattern: error message + actionable fix suggestion.

**Bad:**
```
Error: No module named 'whisper'
```

**Good:**
```
x Backend 'whisper' requirements not met.
  Whisper fine-tuning requires the audio extras.
  Install with: pip install 'forgeml[audio]'
```

**Classical ML specific:**
```
x Task type 'tabular/classification' is not compatible with 'forge train llm'.
  Use 'forge train ml --config forge.yaml' for classical ML tasks.
```

**Audio format errors:**
```
x Audio file is not 16kHz mono WAV: data/clip_001.mp3
  Whisper requires 16kHz sample rate. ForgeML will auto-resample during training.
  To pre-process: forge data prepare --config forge.yaml
```

**DVC not installed:**
```
x DVC is not installed. Data versioning requires DVC.
  Install with: pip install dvc
  Or with S3 support: pip install 'dvc[s3]'
```

### 5.4 Modality Mismatch Guards

Add guards in each `forge train` command to catch modality mismatches early (matching the existing pattern in `train_vision` at lines 375-382):

```python
# In forge train audio:
if not task_type.startswith("audio/"):
    error(
        f"Task type '{task_type}' is not an audio task. "
        "Use 'forge train llm' for text tasks, 'forge train vision' for vision tasks, "
        "or set task.type to an audio task (audio/asr, audio/tts, audio/classification)."
    )
    raise typer.Exit(code=2)

# In forge train ml:
if not task_type.startswith("tabular/"):
    error(
        f"Task type '{task_type}' is not a classical ML task. "
        "Use 'forge train llm' for text, 'forge train vision' for vision, "
        "or set task.type to a tabular task (tabular/classification, tabular/regression, tabular/time_series)."
    )
    raise typer.Exit(code=2)
```

---

## 6. Data Pipeline UX

### 6.1 Augmentation

**Command flow:**

```bash
# Vision augmentation (auto-detects Albumentations)
forge data augment --config forge.yaml --factor 3

# Audio augmentation (auto-detects audiomentations)
forge data augment --config forge.yaml --factor 2

# Text augmentation (auto-detects nlpaug)
forge data augment --config forge.yaml --factor 2
```

**Config-driven augmentation (preferred):**

```yaml
# In forge.yaml
augmentation:
  # Vision
  horizontal_flip: true
  random_crop: true
  color_jitter: 0.3
  # Audio
  noise: true
  speed_perturb: [0.9, 1.1]
  # Text
  synonym_replace: true
  back_translate: false
```

**Output:**
```
i Augmentation plan:
  Source: ./data/train (1,000 samples)
  Target: ./data/train-augmented (3,000 samples)
  Factor: 3x
  Transforms: horizontal_flip, random_crop, color_jitter

Start augmentation? [Y/n]: y

Augmenting... ━━━━━━━━━━━━━━━━━━━━ 100% 3,000/3,000

+ Augmented dataset saved to: ./data/train-augmented
i Original dataset preserved at: ./data/train
```

### 6.2 Validation (Cleanlab)

**Output:**
```
i Validating dataset: ./data/train (1,000 samples)

Data Quality Report
+---------------------+--------+
| Check               | Result |
+---------------------+--------+
| Label Issues        | 23     |
| Near Duplicates     | 12     |
| Outliers            | 5      |
| Class Imbalance     | No     |
| Overall Score       | 0.94   |
+---------------------+--------+

Top label issues:
  1. sample_042.jpg: labeled "cat" (likely "dog", confidence: 0.92)
  2. sample_187.jpg: labeled "car" (likely "truck", confidence: 0.87)
  ...

To auto-fix label issues: forge data validate --config forge.yaml --fix
```

### 6.3 Versioning (DVC)

**First-time setup:**
```bash
forge data version --init
```
```
i Initializing DVC in current directory...
+ DVC initialized
i Added .dvc/ to .gitignore
i Next: forge data version "Initial dataset"
```

**Versioning a dataset:**
```bash
forge data version "Added 500 augmented samples"
```
```
i Tracking: ./data/ (1,500 files, 2.3 GB)
i Creating DVC snapshot...

+ Dataset versioned: v3
i DVC file: data.dvc
i Commit: "Added 500 augmented samples"

To push to remote: dvc push
To list versions: dvc list
```

---

## 7. Progressive Disclosure

### 7.1 Principles

ForgeML currently does progressive disclosure well:
- `forge init` with interactive prompts (no flags needed)
- `backend: auto` hides backend selection complexity
- Default configs have sensible values with commented-out advanced options
- Templates provide starting points; samples provide complete working configs

Phase 3 should continue this pattern:

1. **Level 1 (Beginner):** `forge init my-project --template audio/asr` -> get a working config, run `forge train audio`
2. **Level 2 (Intermediate):** Modify YAML to change model, dataset, hyperparameters
3. **Level 3 (Advanced):** Add augmentation config, hyperparameter search, custom data pipeline

### 7.2 Minimal Configs

Each new modality should have a minimal config that works with just 3-4 fields:

**Minimal audio:**
```yaml
task:
  type: "audio/asr"
model:
  name: "openai/whisper-large-v3"
dataset:
  name: "mozilla-foundation/common_voice_16_1"
```
Everything else uses defaults from `defaults.py`.

**Minimal classical ML:**
```yaml
task:
  type: "tabular/classification"
model:
  name: "xgboost"
dataset:
  path: "./data/train.csv"
  columns:
    target: "churn"
```

### 7.3 Help Text

Each command's help text should include a minimal example:

```
$ forge train audio --help

Train an audio model (ASR, TTS, or classification).

Example:
  forge train audio --config forge.yaml
  forge train audio -c whisper-config.yaml --quiet --yes

Options:
  -c, --config PATH    Config YAML [default: forge.yaml]
  -y, --yes            Skip confirmation
  -q, --quiet          Suppress warnings
  ...
```

---

## 8. Suggested Tests

### 8.1 CLI Command Tests

```python
# test_train_audio_command.py
def test_train_audio_rejects_non_audio_task():
    """Verify forge train audio rejects text/chat task types."""
    result = runner.invoke(train_app, ["audio", "--config", "text-chat.yaml", "--yes"])
    assert result.exit_code == 2
    assert "not an audio task" in result.output

def test_train_audio_shows_correct_summary():
    """Verify audio training summary includes sample_rate and language."""
    # Mock backend, use whisper config
    assert "Sample Rate" in result.output or "Language" in result.output

def test_train_ml_no_gpu_detection():
    """Verify forge train ml skips GPU/CUDA detection."""
    # Classical ML should not call detect_hardware()
    assert "CUDA" not in result.output
    assert "VRAM" not in result.output

def test_train_ml_no_tensorboard_option():
    """Verify forge train ml does not have --tensorboard-auto."""
    result = runner.invoke(train_app, ["ml", "--help"])
    assert "--tensorboard-auto" not in result.output
```

### 8.2 Config Validation Tests

```python
# test_config_phase3.py
def test_audio_config_loads():
    """Verify audio/asr config passes Pydantic validation."""
    cfg = load_config("configs/templates/audio-asr.yaml")
    assert cfg.task.type == "audio/asr"

def test_tabular_config_no_lora():
    """Verify tabular configs default to lora.enabled=False."""
    cfg = load_config("configs/templates/tabular-classification.yaml")
    assert cfg.lora.enabled is False

def test_tabular_config_with_lora_error():
    """Verify tabular config with lora.enabled=True warns/errors."""
    # Depends on implementation choice

def test_audio_config_defaults():
    """Verify audio defaults include sample_rate=16000."""
    defaults = get_defaults("audio/asr")
    assert defaults["training"]["sample_rate"] == 16000

def test_multimodal_config_loads():
    """Verify multimodal/vlm config passes validation."""
    cfg = load_config("configs/templates/multimodal-vlm.yaml")
    assert cfg.task.type == "multimodal/vlm"
```

### 8.3 Init Template Tests

```python
# test_init_phase3.py
def test_init_audio_asr_template():
    """Verify forge init with audio/asr creates valid config."""
    result = runner.invoke(app, ["init", "test-project", "--template", "audio/asr", "--no-interactive"])
    assert result.exit_code == 0
    assert (Path("test-project") / "forge.yaml").exists()
    # Verify next steps say "forge train audio"
    assert "forge train audio" in result.output

def test_init_tabular_template():
    """Verify forge init with tabular/classification creates valid config."""
    result = runner.invoke(app, ["init", "test-project", "--template", "tabular/classification", "--no-interactive"])
    assert result.exit_code == 0
    assert "forge train ml" in result.output

def test_valid_templates_includes_phase3():
    """Verify VALID_TEMPLATES includes all Phase 3 templates."""
    from forgeml.cli.init_cmd import VALID_TEMPLATES
    assert "audio/asr" in VALID_TEMPLATES
    assert "multimodal/vlm" in VALID_TEMPLATES
    assert "tabular/classification" in VALID_TEMPLATES
```

### 8.4 Backend Registry Tests

```python
# test_backend_registry_phase3.py
def test_modality_priority_includes_audio():
    """Verify _MODALITY_PRIORITY has audio backends."""
    from forgeml.backends.registry import _MODALITY_PRIORITY
    assert "audio" in _MODALITY_PRIORITY

def test_modality_priority_includes_tabular():
    """Verify _MODALITY_PRIORITY has tabular backends."""
    from forgeml.backends.registry import _MODALITY_PRIORITY
    assert "tabular" in _MODALITY_PRIORITY

def test_install_hints_phase3():
    """Verify install hints exist for Phase 3 task types."""
    # Trigger a BackendError for audio/asr and verify install hint
```

### 8.5 Data Pipeline Tests

```python
# test_data_commands.py
def test_data_augment_help():
    result = runner.invoke(data_app, ["augment", "--help"])
    assert result.exit_code == 0

def test_data_validate_help():
    result = runner.invoke(data_app, ["validate", "--help"])
    assert result.exit_code == 0

def test_data_version_help():
    result = runner.invoke(data_app, ["version", "--help"])
    assert result.exit_code == 0
```

### 8.6 Pipeline Runner Tests

```python
# test_pipeline_runner.py
def test_run_pipeline_dry_run():
    """Verify --dry-run shows pipeline plan without executing."""
    result = runner.invoke(run_app, ["pipeline.yaml", "--dry-run"])
    assert "prepare-data" in result.output
    assert "train-model" in result.output

def test_run_pipeline_validates_dependencies():
    """Verify circular dependencies are detected."""
    # Create pipeline.yaml with circular dep
    result = runner.invoke(run_app, ["circular.yaml", "--dry-run"])
    assert result.exit_code != 0
    assert "circular" in result.output.lower()
```

---

## 9. Recommendations

### P0 (Must Have)

1. **Maintain `forge train <modality>` consistency.** Every new training command must follow the exact same option signature and flow as `train_llm` and `train_vision`. No exceptions. Shared logic should be extracted from existing code into `_helpers.py` (it already serves this purpose).

2. **Classical ML must not require GPU fields.** The `forge train ml` command must skip GPU detection, LoRA display, and sequence length display entirely. The training summary should be adapted per modality.

3. **Install hint coverage.** Every new task type must have an entry in the `_hints` dict in `backends/registry.py`. Users hitting "no backend found" must see the exact `pip install` command.

4. **Template coverage.** Every new task type must have a corresponding template YAML in `configs/templates/` and an entry in `VALID_TEMPLATES` + `_TEMPLATE_FILE_MAP` in `init_cmd.py`.

### P1 (Should Have)

5. **Modality-aware training summary.** Extend `show_training_summary()` to conditionally display fields based on the modality. Audio shows sample_rate/language; classical ML shows algorithm/features/CV; text/vision continue showing current fields.

6. **New `Modality` enum values.** Add `TABULAR = "tabular"` to the `Modality` enum in `tasks/types.py`. The existing `AUDIO` and `MULTIMODAL` values are already defined.

7. **`pyproject.toml` extras.** Add `audio`, `audio-tts`, `multimodal`, `ml`, `ml-timeseries`, `data-pipeline` extras groups with the appropriate dependencies.

8. **Error message consistency.** All new error paths must follow the `error("message") + raise typer.Exit(code=N)` pattern established in existing commands. Use the new exception types.

9. **Modality-specific next steps.** Add `show_audio_next_steps()`, `show_ml_next_steps()`, `show_multimodal_next_steps()` following the existing helper pattern.

### P2 (Nice to Have)

10. **Hyperparameter search via config.** Add optional `search:` section to `ForgeConfig` that triggers Optuna mode transparently within `forge train` commands. No new CLI command needed.

11. **Pipeline runner with Rich Live display.** The `forge run` command should use Rich Live to show real-time step progress, similar to the existing `TrainingProgressDisplay` class.

12. **Data pipeline commands.** `forge data augment`, `validate`, `version` are valuable but can be basic initially. The key is having the CLI entry points registered so they show in `forge data --help`.

13. **Confusion matrix display.** For classical ML evaluation, use Rich's grid/table to render a confusion matrix inline in the terminal.

14. **Sample configs.** Add at least one sample config per new modality (e.g., `whisper-arabic.yaml`, `xgboost-titanic.yaml`, `llava-vlm.yaml`) to `configs/samples/`.

### P3 (Future)

15. **Plugin-style modality registration.** As more modalities are added, consider a plugin-based approach where modalities self-register their CLI commands, config schemas, and templates. This prevents the central `app.py` and `init_cmd.py` from growing indefinitely.

16. **Config auto-completion.** Investigate shell completion for `--template` values and task types using Typer's completion features.

17. **Interactive pipeline builder.** A TUI mode (Phase 4) could offer interactive pipeline construction, but the YAML-first approach is correct for Phase 3.
