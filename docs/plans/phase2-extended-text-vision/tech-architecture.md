# Phase 2 Technical Architecture Analysis

## 1. Current Architecture Summary

### 1.1 Backend System (`src/forgeml/backends/`)

The backend system follows a clean ABC pattern:

- **`BaseBackend`** (ABC): defines `name`, `supported_tasks`, `check_requirements()`, `train()`, `estimate_resources()`
- **`LLMBackend(BaseBackend)`**: adds `merge_lora()` and `get_tokenizer()` for LLM-specific workflows
- **`BackendRegistry`**: module-level dict `_REGISTRY` mapping name -> class; `_discover_backends()` runs on import; `get_for_task()` uses priority list `["unsloth", "trl"]`
- **Registered backends**: `UnslothBackend`, `TRLSFTBackend`, `TRLDPOBackend`

Key observations:
- All backends share the same `train()` signature: `(config: ForgeConfig, dataset: Any, callbacks, log_file, quiet, run_id) -> TrainResult`
- The `TrainResult` dataclass is generic enough for any modality (model_path, metrics dict, artifacts list)
- The callback protocol (`TrainingCallback`) is HF Trainer-oriented (on_train_begin, on_step, on_epoch_end, on_log, on_save)
- `RichProgressCallback` and `RichTrainingSummaryCallback` depend on `transformers.TrainerCallback` — they cannot be reused directly by non-HF backends (Ultralytics, Diffusers, sentence-transformers)

### 1.2 Task System (`src/forgeml/tasks/`)

- **`Modality`** enum: `TEXT`, `VISION`, `AUDIO`, `MULTIMODAL` (vision and audio already declared)
- **`TaskType`**: frozen dataclass `(modality, subtask)` parsed from `"modality/subtask"` strings
- **`TaskInfo`**: frozen dataclass with `task_type`, `description`, `default_backend`, `supported_formats`
- **Registry**: module-level dict `_registry`, auto-populated by `tasks/text.py` on import
- **Registered tasks**: `text/chat`, `text/instruction`, `text/completion`, `text/dpo`

Extension point: add new files like `tasks/vision.py`, `tasks/embedding.py` that register new TaskInfo entries.

### 1.3 Config System (`src/forgeml/config/`)

- **`ForgeConfig`** (Pydantic v2 root): `task`, `backend`, `model`, `lora`, `training`, `dataset`, `output`, `monitoring`, `llamacpp`, `ollama`
- All sub-models use `extra="forbid"` except `DatasetConfig` which uses `extra="allow"`
- **`defaults.py`**: `_BASE_DEFAULTS` + `_TASK_DEFAULTS` per task type, merged at load time
- **`loader.py`**: `load_config()` reads YAML, merges defaults -> YAML -> CLI overrides, validates with Pydantic
- **Backend validator** currently hardcodes `{"auto", "unsloth", "trl"}` — must be extended

### 1.4 Data Layer (`src/forgeml/data/`)

- **`DataFormat`** enum: `CHATML`, `ALPACA`, `SHAREGPT`, `DPO_PAIRS`, `COMPLETION`
- **Column mappings**: `_COLUMN_MAPPINGS` + `_OPTIONAL_COLUMNS` per format
- **Loader**: supports local JSONL/JSON/CSV and HuggingFace Hub; returns HF `Dataset`
- **Processors**: format-specific `_process_*` functions that produce a `text` column for SFT or pass-through for DPO
- **Validation**: checks required columns, empty samples, dataset size warnings

Data layer is text-only. Vision/embedding formats will need new DataFormat entries, column mappings, processors, and potentially a different loader path (ImageFolder, YOLO txt, triplet pairs).

### 1.5 CLI Layer (`src/forgeml/cli/`)

- `forge train llm` is the only training command
- `_resolve_backend()` dispatches config to backend registry
- Data load -> validate -> process -> train pipeline is in `train_llm()`
- `forge convert`, `forge serve`, `forge chat`, `forge hardware`, `forge init`, `forge tensorboard` exist

### 1.6 Dependency Management (`pyproject.toml`)

Current optional dep groups: `dev`, `torch`, `unsloth`, `trl`, `monitoring`, `all`. The `all` group includes `torch`, `trl`, `monitoring`.

---

## 2. Backend Extensions

### 2.1 TRL Extension for RLHF/PPO/KTO/ORPO

**Approach**: Add new backend classes in `backends/trl.py` (or a new `backends/trl_rl.py` to keep file size manageable).

TRL already provides:
- `PPOTrainer` + `PPOConfig` for RLHF/PPO
- `KTOTrainer` + `KTOConfig` for Kahneman-Tversky Optimization
- `ORPOTrainer` + `ORPOConfig` for Odds Ratio Preference Optimization

**New classes needed:**

```
TRLPPOBackend(LLMBackend)    -> supported_tasks: ["text/rlhf"]
TRLKTOBackend(LLMBackend)    -> supported_tasks: ["text/kto"]
TRLORPOBackend(LLMBackend)   -> supported_tasks: ["text/orpo"]
```

**Key differences from existing TRL backends:**
- PPO requires a reward model (extra config field `model.reward_model`)
- PPO uses a different training loop: generate -> score -> optimize
- KTO needs `(prompt, completion, label)` format (label = True/False for desirable/undesirable)
- ORPO is similar to DPO but uses odds ratio loss; same data format as DPO

**Config model changes:**
- Add `reward_model: str | None = None` to `ModelConfig`
- Add `beta: float = 0.1` to `TrainingConfig` (DPO/KTO/ORPO beta parameter)
- Add `method: str = "sft"` to `TrainingConfig` to distinguish SFT/DPO/PPO/KTO/ORPO within a backend

**Registration in `_discover_backends()`:**
```python
register_backend("trl-ppo", TRLPPOBackend)
register_backend("trl-kto", TRLKTOBackend)
register_backend("trl-orpo", TRLORPOBackend)
```

**Backend validator** in `ForgeConfig.validate_backend` must be updated to accept these new names, or better yet, switch to dynamic validation that checks the registry.

### 2.2 Continued Pretraining (`text/completion`)

This task type already exists and is supported by both Unsloth and TRL SFT backends. The `text/completion` task with `completion` data format and `text` column is all that is needed. The design doc's `text/code` task is essentially `text/completion` or `text/instruction` with code-specific preprocessing.

**New task: `text/code`**
- Register in `tasks/text.py` with `supported_formats=("code_alpaca", "completion")`
- Add `code_alpaca` DataFormat with columns `instruction`, `output`, `language` (optional)
- Preprocessing: optional `strip_comments`, `normalize_indentation` — implement as a processor option
- Default `max_seq_length: 8192` for code tasks

### 2.3 sentence-transformers Backend

**New file: `backends/sentence_transformers.py`**

sentence-transformers has its own Trainer-like API. It does NOT use HF Trainer internally for most training methods (MNRL, triplet, contrastive, CoSENT). However, sentence-transformers v3+ does use HF Trainer under the hood.

**New class:**
```python
class SentenceTransformersBackend(BaseBackend):
    name = "sentence-transformers"
    supported_tasks = ["text/embedding", "text/retrieval"]
```

This backend should NOT extend `LLMBackend` since embeddings don't need `merge_lora()` or `get_tokenizer()` in the same way. However, we may want a new intermediate base class or just use `BaseBackend` directly.

**Key implementation details:**
- Uses `SentenceTransformer` model loading
- Training losses: `MultipleNegativesRankingLoss` (MNRL), `TripletLoss`, `CosineSimilarityLoss`, `MatryoshkaLoss` wrapper
- Data format: triplet (anchor, positive, negative) or scored pair (sentence1, sentence2, score)
- ONNX export is natively supported by sentence-transformers
- Matryoshka dimensions configured in training section

**Callback bridging**: sentence-transformers v3 uses HF Trainer, so `RichProgressCallback` could work. For older versions, we need a custom adapter.

### 2.4 Vision Classification Backend (timm + HF ViT)

**New file: `backends/vision_classification.py`**

**New intermediate base class:**
```python
class VisionBackend(BaseBackend):
    """Extended base class for vision-specific backends."""

    @abstractmethod
    def export_onnx(self, model_path: str, output_path: str) -> str:
        """Export the trained model to ONNX format."""
```

**Class: `VisionClassificationBackend(VisionBackend)`**
- `supported_tasks = ["vision/classification"]`
- Uses HF `Trainer` with `AutoModelForImageClassification` + `AutoImageProcessor`
- Training args: standard HF TrainingArguments with image-specific settings
- Data loading: `ImageFolder` format (directory structure = class labels) or HF datasets with image column
- Augmentation: horizontal flip, random crop, color jitter, normalize
- Since this uses HF Trainer, `RichProgressCallback` works directly

**Alternative: timm backend**
- timm has its own training script but no Trainer abstraction
- Recommend using HF Transformers ViT models (which load timm models via `AutoModel`) to stay within the HF Trainer ecosystem
- This avoids writing a custom training loop

### 2.5 Object Detection Backend (Ultralytics YOLO)

**New file: `backends/ultralytics.py`**

**Class: `UltralyticsBackend(VisionBackend)`**
- `supported_tasks = ["vision/object_detection", "vision/segmentation"]`
- Ultralytics has its own training API: `model.train(data=yaml_path, epochs=N, ...)`
- Does NOT use HF Trainer — needs custom progress bridging
- Data format: YOLO txt format (one txt per image, class x_center y_center width height)
- Requires a `data.yaml` file pointing to train/val/test image dirs and class names

**Key implementation challenges:**
- Ultralytics manages its own training loop, optimizer, scheduler
- We need to map ForgeConfig fields to Ultralytics training args
- Progress display: Ultralytics has its own tqdm/Rich output; we should suppress it and inject our own callback
- Ultralytics uses callbacks: `on_train_start`, `on_train_epoch_end`, `on_fit_epoch_end`, `on_train_end`

**Config mapping:**
```
config.training.epochs -> epochs
config.training.batch_size -> batch
config.training.learning_rate -> lr0
config.model.name -> "yolov8m.pt" (model size variant)
config.dataset.path -> data.yaml path
```

**License note**: Ultralytics is AGPL-3.0. ForgeML is MIT. Since Ultralytics is an optional dependency imported at runtime (not bundled), this should be fine, but should be documented.

### 2.6 Image Generation Backend (Diffusers)

**New file: `backends/diffusers.py`**

**Class: `DiffusersBackend(VisionBackend)`**
- `supported_tasks = ["vision/generation"]`
- Methods: LoRA finetuning, DreamBooth, Textual Inversion
- Uses diffusers training scripts or custom training loop with `StableDiffusionPipeline`

**Key implementation details:**
- DreamBooth/LoRA training uses accelerate + custom training loop (diffusers examples)
- Does NOT use HF Trainer — needs custom training loop wrapper
- Data: image directory + prompts (instance_prompt, class_prompt for DreamBooth)
- Prior preservation: optional generation of class images
- Output: LoRA weights (safetensors) or full pipeline checkpoint

**Training approach:**
- Adapt the diffusers example scripts as a backend
- Map ForgeConfig to diffusers training args
- Custom progress callback wrapping our Rich display

**Config additions needed:**
- `model.vae: str | None` — optional VAE override
- `training.method: str` — "lora", "dreambooth", "textual_inversion"
- `training.max_train_steps: int | None` — step-based training (Diffusers often uses steps, not epochs)
- `training.prior_preservation: bool`
- `training.prior_loss_weight: float`

---

## 3. New Task Types

### 3.1 New Task Registrations

**File: `tasks/text.py`** (extend existing):
```python
# text/code
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TEXT, subtask="code"),
    description="Code finetuning with instruction/completion data.",
    default_backend="unsloth",
    supported_formats=("code_alpaca", "completion"),
))

# text/rlhf
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TEXT, subtask="rlhf"),
    description="RLHF training with PPO and reward model.",
    default_backend="trl",
    supported_formats=("rlhf",),
))

# text/kto
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TEXT, subtask="kto"),
    description="Kahneman-Tversky Optimization with binary preference data.",
    default_backend="trl",
    supported_formats=("kto",),
))

# text/orpo
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TEXT, subtask="orpo"),
    description="Odds Ratio Preference Optimization training.",
    default_backend="trl",
    supported_formats=("dpo",),  # Same format as DPO
))

# text/embedding
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TEXT, subtask="embedding"),
    description="Embedding model finetuning with contrastive learning.",
    default_backend="sentence-transformers",
    supported_formats=("triplet", "scored_pair"),
))

# text/retrieval
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TEXT, subtask="retrieval"),
    description="Retrieval model finetuning for search and ranking.",
    default_backend="sentence-transformers",
    supported_formats=("triplet", "scored_pair"),
))
```

**New file: `tasks/vision.py`**:
```python
# vision/classification
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.VISION, subtask="classification"),
    description="Image classification finetuning (ViT, timm models).",
    default_backend="transformers-vision",
    supported_formats=("imagefolder", "hf_image"),
))

# vision/object_detection
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.VISION, subtask="object_detection"),
    description="Object detection training (YOLO).",
    default_backend="ultralytics",
    supported_formats=("yolo_txt", "coco"),
))

# vision/generation
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.VISION, subtask="generation"),
    description="Image generation finetuning (Stable Diffusion LoRA/DreamBooth).",
    default_backend="diffusers",
    supported_formats=("dreambooth", "lora_images"),
))
```

**Auto-import in `tasks/__init__.py`**: Add `from forgeml.tasks import vision` alongside the existing `from forgeml.tasks import text`.

### 3.2 Data Format Extensions

**New DataFormat entries in `data/formats.py`:**

```python
# Text formats
CODE_ALPACA = "code_alpaca"       # instruction, output, language(opt)
KTO = "kto"                       # prompt, completion, label (bool)
RLHF = "rlhf"                    # prompt, chosen, rejected (like DPO but for PPO ref)
TRIPLET = "triplet"              # anchor, positive, negative
SCORED_PAIR = "scored_pair"       # sentence1, sentence2, score

# Vision formats
IMAGEFOLDER = "imagefolder"       # directory structure
HF_IMAGE = "hf_image"            # HF dataset with image column
YOLO_TXT = "yolo_txt"            # YOLO annotation format
COCO = "coco"                    # COCO JSON annotation
DREAMBOOTH = "dreambooth"        # image directory + prompt
LORA_IMAGES = "lora_images"      # image + caption pairs
```

**Column mappings:**
```python
CODE_ALPACA: ["instruction", "output"]
KTO: ["prompt", "completion", "label"]
RLHF: ["prompt", "chosen", "rejected"]  # Same as DPO
TRIPLET: ["anchor", "positive", "negative"]
SCORED_PAIR: ["sentence1", "sentence2", "score"]
IMAGEFOLDER: []  # Directory structure, no columns
HF_IMAGE: ["image", "label"]
YOLO_TXT: []  # File-based annotations
COCO: ["image", "annotations"]
DREAMBOOTH: []  # File-based
LORA_IMAGES: ["image", "text"]
```

### 3.3 Data Loader Extensions

The current loader only handles JSONL/JSON/CSV and HF Hub datasets. For vision tasks:

**Option A (recommended)**: Extend `load_training_data()` with format-aware dispatch:
```python
def load_training_data(config: DatasetConfig) -> Any:
    format = config.format
    if format in ("imagefolder", "yolo_txt", "dreambooth"):
        return _load_image_data(config)
    elif format in ("triplet", "scored_pair"):
        return _load_text_pairs(config)
    else:
        return _load_text_data(config)  # existing logic
```

**Option B**: Keep the loader as-is for text, add a separate `data/vision_loader.py` and `data/embedding_loader.py`.

Recommendation: **Option B** to keep files focused. The backend's `train()` method would call the appropriate loader based on task type. The CLI `train` command currently calls `load_training_data()` directly; this should be moved into the backend or behind a factory function.

---

## 4. Config Model Extensions

### 4.1 ForgeConfig Changes

```python
class ForgeConfig(BaseModel):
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
    # NEW Phase 2 additions:
    evaluation: EvaluationConfig = EvaluationConfig()    # lm-eval, perplexity
    publishing: PublishingConfig = PublishingConfig()     # HF Hub, Ollama
    export: ExportConfig = ExportConfig()                 # ONNX, GGUF, etc.
```

### 4.2 New Config Sub-Models

```python
class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    engine: str = "lm-eval"  # "lm-eval" | "perplexity" | "both"
    tasks: list[str] = []    # e.g. ["hellaswag", "arc_easy"]
    num_fewshot: int | None = None
    batch_size: str | int = "auto"
    limit: int | None = None  # limit samples for quick eval

class PublishingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hub_repo: str | None = None          # e.g. "my-org/my-model"
    hub_token: str | None = None         # or use HF_TOKEN env
    private: bool = True
    upload_gguf: bool = False
    upload_onnx: bool = False
    create_model_card: bool = True

class ExportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formats: list[str] = []  # e.g. ["onnx", "gguf", "coreml", "tflite"]
    onnx_opset: int = 17
    onnx_quantize: bool = False  # dynamic quantization for ONNX
```

### 4.3 ModelConfig Extensions

```python
class ModelConfig(BaseModel):
    name: str
    quantization: str | None = None
    dtype: str | None = None
    trust_remote_code: bool = False
    max_seq_length: int | None = None
    # NEW:
    reward_model: str | None = None     # For PPO/RLHF
    num_labels: int | None = None       # For classification
    classifier_dropout: float | None = None
    vae: str | None = None              # For Diffusers
    freeze_vision: bool = False         # For VLM
```

### 4.4 TrainingConfig Extensions

```python
class TrainingConfig(BaseModel):
    # Existing fields...
    # NEW:
    method: str = "sft"                     # sft, dpo, ppo, kto, orpo, classification, lora, dreambooth
    max_train_steps: int | None = None      # Step-based training (Diffusers)
    early_stopping_patience: int | None = None
    early_stopping_metric: str | None = None
    beta: float = 0.1                       # DPO/KTO/ORPO beta
    optimizer: str = "adamw"                # Support for different optimizers
    mixed_precision: str | None = None      # "fp16", "bf16", "no"
```

### 4.5 Backend Validator Update

Replace the hardcoded backend set with dynamic registry validation:

```python
@field_validator("backend")
@classmethod
def validate_backend(cls, v: str) -> str:
    if v == "auto":
        return v
    # Defer to runtime check since backends register on import
    # Just validate format here
    if not v.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"Invalid backend name: '{v}'")
    return v
```

Actual backend existence check happens in `_resolve_backend()` at train time.

### 4.6 Defaults Extensions

Add task-specific defaults to `defaults.py`:

```python
_TASK_DEFAULTS = {
    # Existing...
    "text/code": {
        "dataset": {"format": "code_alpaca"},
        "training": {"max_seq_length": 8192},
    },
    "text/embedding": {
        "dataset": {"format": "triplet"},
        "training": {"epochs": 3, "batch_size": 32, "learning_rate": 2e-5},
        "lora": {"enabled": False},
    },
    "vision/classification": {
        "dataset": {"format": "imagefolder"},
        "training": {"epochs": 20, "batch_size": 32, "learning_rate": 5e-5},
        "lora": {"enabled": False},
    },
    "vision/object_detection": {
        "dataset": {"format": "yolo_txt"},
        "training": {"epochs": 100, "batch_size": 16},
        "lora": {"enabled": False},
    },
    "vision/generation": {
        "dataset": {"format": "dreambooth"},
        "training": {"max_train_steps": 1000, "batch_size": 1, "learning_rate": 1e-4},
    },
}
```

---

## 5. Evaluation System Design

### 5.1 lm-eval-harness Integration

**New module: `src/forgeml/evaluation/`**

```
evaluation/
    __init__.py
    base.py            # BaseEvaluator ABC
    lm_eval.py         # lm-eval-harness wrapper
    perplexity.py      # GGUF perplexity via llama.cpp
    results.py         # EvalResult dataclass
```

**`BaseEvaluator`:**
```python
class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, model_path: str, config: EvaluationConfig) -> EvalResult:
        """Run evaluation and return results."""

    @abstractmethod
    def check_requirements(self) -> bool:
        """Check dependencies."""
```

**`LMEvalEvaluator`:**
- Wraps `lm_eval.simple_evaluate()` Python API (preferred over subprocess)
- Supports HF model path (local or Hub)
- Maps config.evaluation.tasks to lm-eval task names
- Returns benchmark scores per task

```python
def evaluate(self, model_path: str, config: EvaluationConfig) -> EvalResult:
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    model = HFLM(pretrained=model_path, batch_size=config.batch_size)
    results = simple_evaluate(
        model=model,
        tasks=config.tasks,
        num_fewshot=config.num_fewshot,
        limit=config.limit,
    )
    return EvalResult(scores=results["results"], raw=results)
```

### 5.2 GGUF Perplexity via llama.cpp

**`PerplexityEvaluator`:**
- Uses the existing `llamacpp/manager.py` to locate the `llama-perplexity` binary
- Runs perplexity calculation as a subprocess via `safe_run()`
- Parses output to extract perplexity score

```python
def evaluate(self, model_path: str, config: EvaluationConfig) -> EvalResult:
    cmd = [str(perplexity_binary), "-m", model_path, "-f", test_file, ...]
    result = safe_run(cmd, timeout=3600)
    perplexity = _parse_perplexity_output(result.stdout)
    return EvalResult(scores={"perplexity": perplexity})
```

### 5.3 Quant Comparison

Automate comparing multiple quantization levels:

```python
def compare_quants(gguf_path: str, quant_types: list[str]) -> dict[str, EvalResult]:
    results = {}
    for qt in quant_types:
        quantized = quantize_gguf(gguf_path, ..., quant_type=qt)
        result = perplexity_evaluator.evaluate(quantized, config)
        results[qt] = result
    return results
```

### 5.4 CLI Integration

```
forge eval lm-eval --model ./output/merged --tasks hellaswag,arc_easy
forge eval perplexity --model output.gguf --test-file wikitext.txt
forge eval quant-compare --model output.f16.gguf --quants q4_k_m,q5_k_m,q8_0
```

New Typer sub-app `eval_app` registered in `cli/app.py`.

---

## 6. HuggingFace Hub Publishing

### 6.1 Implementation

**New module: `src/forgeml/publishing/`**

```
publishing/
    __init__.py
    hub.py             # HuggingFace Hub upload
    model_card.py      # Auto-generated model cards
```

**`hub.py`:**
```python
from huggingface_hub import HfApi, create_repo, upload_folder

def publish_to_hub(
    model_path: str,
    repo_id: str,
    config: PublishingConfig,
    train_result: TrainResult | None = None,
) -> str:
    api = HfApi(token=config.hub_token or os.environ.get("HF_TOKEN"))

    # Create repo if needed
    create_repo(repo_id, private=config.private, exist_ok=True, token=api.token)

    # Upload model files
    api.upload_folder(folder_path=model_path, repo_id=repo_id)

    # Upload GGUF if configured and exists
    if config.upload_gguf:
        _upload_gguf_files(api, repo_id, model_path)

    # Upload ONNX if configured and exists
    if config.upload_onnx:
        _upload_onnx_files(api, repo_id, model_path)

    # Create/update model card
    if config.create_model_card:
        card = generate_model_card(config, train_result)
        api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=repo_id)

    return f"https://huggingface.co/{repo_id}"
```

### 6.2 CLI Integration

```
forge publish hub --model ./output/merged --repo my-org/my-model
forge publish hub --model ./output/merged --repo my-org/my-model --gguf --onnx
```

Or as a post-training step in `forge.yaml`:
```yaml
publishing:
  hub_repo: "my-org/my-model"
  private: true
  upload_gguf: true
  create_model_card: true
```

---

## 7. ONNX Export Pipeline

### 7.1 Implementation

**New module: `src/forgeml/export/`**

```
export/
    __init__.py
    onnx.py            # ONNX export for all model types
    base.py            # BaseExporter ABC
```

**Text/LLM ONNX export:**
- Use `optimum` library: `from optimum.onnxruntime import ORTModelForCausalLM`
- `ORTModelForCausalLM.from_pretrained(model_path, export=True)`
- Or `optimum-cli export onnx` via subprocess

**Vision ONNX export:**
- For HF models: `optimum` works the same way
- For Ultralytics: `model.export(format="onnx")` — built-in
- For Diffusers: `optimum.onnxruntime.ORTStableDiffusionPipeline` — experimental

**Embedding ONNX export:**
- sentence-transformers has built-in ONNX export: `model.save_pretrained(path, safe_serialization=True)` + manual ONNX conversion
- Or use optimum

**BaseExporter pattern:**
```python
class BaseExporter(ABC):
    @abstractmethod
    def export(self, model_path: str, output_path: str, config: ExportConfig) -> str:
        """Export model and return output path."""

class ONNXExporter(BaseExporter):
    def export(self, model_path: str, output_path: str, config: ExportConfig) -> str:
        from optimum.onnxruntime import ORTModel
        ort_model = ORTModel.from_pretrained(model_path, export=True)
        ort_model.save_pretrained(output_path)
        return output_path
```

### 7.2 CLI Integration

```
forge export onnx --model ./output/merged --output ./output/onnx
forge export onnx --model ./output/merged --quantize  # dynamic quantization
```

---

## 8. Architectural Refactoring Recommendations

### 8.1 Backend Auto-Discovery Refactor

Current `_discover_backends()` hardcodes imports. For Phase 2 with 8+ backends, switch to entry-point or directory-scan discovery:

```python
def _discover_backends() -> None:
    """Auto-discover backends from the backends package."""
    import importlib
    import pkgutil

    from forgeml import backends as backends_pkg

    for importer, modname, ispkg in pkgutil.iter_modules(backends_pkg.__path__):
        if modname.startswith("_") or modname in ("base", "registry", "result", "callbacks", "rich_callback"):
            continue
        try:
            importlib.import_module(f"forgeml.backends.{modname}")
        except ImportError:
            pass  # Optional backend with missing deps
```

Each backend module registers itself at module level:
```python
# In backends/ultralytics.py
from forgeml.backends.registry import register_backend
register_backend("ultralytics", UltralyticsBackend)
```

### 8.2 Training Command Generalization

Current `forge train llm` is LLM-specific. Need additional commands:

```
forge train llm --config forge.yaml           # Existing
forge train vision --config forge.yaml        # NEW: vision tasks
forge train embedding --config forge.yaml     # NEW: embedding tasks
```

Or better, a **single unified command** that dispatches by task type:

```
forge train --config forge.yaml
```

The task type in the YAML determines the entire pipeline. The `_resolve_backend()` function already does this for backend selection. Extend to also resolve data loading and processing.

**Recommended approach**: Keep `forge train llm` for backward compatibility, add `forge train` as a unified entry point:

```python
@train_app.command("run")  # or just default
def train_run(config: str, ...):
    cfg = load_config(config_path)
    task_type = cfg.task.type
    modality = task_type.split("/")[0]

    # Dispatch to modality-specific pipeline
    if modality == "text":
        _train_text(cfg, ...)
    elif modality == "vision":
        _train_vision(cfg, ...)
    else:
        error(f"Unsupported modality: {modality}")
```

### 8.3 Callback System Generalization

The current callback protocol is Trainer-oriented. Non-HF backends (Ultralytics, Diffusers custom loop) need a bridge.

**Recommendation**: Keep the existing `TrainingCallback` protocol as the ForgeML-level callback. Each backend bridges its own callback system to this protocol internally.

For Ultralytics:
```python
# Inside UltralyticsBackend.train():
def _ultralytics_callback_bridge(trainer):
    for cb in callbacks:
        cb.on_step(step=trainer.epoch, loss=trainer.loss_items.mean())

model.add_callback("on_fit_epoch_end", _ultralytics_callback_bridge)
```

For Diffusers custom loop:
```python
# Inside the training loop
for step, batch in enumerate(dataloader):
    loss = ...
    for cb in callbacks:
        cb.on_step(step=step, loss=loss.item())
```

### 8.4 Rich Progress for Non-HF Backends

The `RichProgressCallback` extends `transformers.TrainerCallback` which won't work for Ultralytics/Diffusers. Create a standalone version:

**New file: `backends/progress.py`**
```python
class ForgeProgressDisplay:
    """Standalone Rich progress display for non-HF backends."""

    def __init__(self, total_steps: int, run_id: str | None = None):
        ...

    def update(self, step: int, metrics: dict[str, float]) -> None:
        """Update progress bar and metrics display."""

    def finish(self) -> None:
        """Stop the live display and show summary."""
```

This is used by Ultralytics and Diffusers backends directly, while HF-based backends continue using `RichProgressCallback`.

---

## 9. Dependency Management Strategy

### 9.1 Optional Dependency Groups

```toml
[project.optional-dependencies]
# Existing
dev = ["pytest>=8.0", "pytest-cov>=5.0", "ruff>=0.4", "mypy>=1.10"]
torch = ["torch>=2.0", "transformers>=4.40", "datasets>=2.19", "accelerate>=0.30", "peft>=0.11"]
unsloth = ["unsloth>=2024.0", "trl>=0.8", "bitsandbytes>=0.43", ...]
trl = ["trl>=0.8", "bitsandbytes>=0.43", ...]
monitoring = ["tensorboard>=2.16", ...]

# NEW Phase 2 groups
sentence-transformers = ["sentence-transformers>=3.0", "torch>=2.0", "transformers>=4.40", "datasets>=2.19"]
vision = ["torch>=2.0", "transformers>=4.40", "datasets>=2.19", "torchvision>=0.17", "timm>=1.0", "Pillow>=10.0"]
ultralytics = ["ultralytics>=8.2"]
diffusers = ["diffusers>=0.28", "torch>=2.0", "transformers>=4.40", "accelerate>=0.30", "Pillow>=10.0"]
eval = ["lm-eval>=0.4"]
hub = ["huggingface_hub>=0.23"]
onnx = ["optimum>=1.19", "onnx>=1.16", "onnxruntime>=1.18"]

# Composite groups
text-all = ["forgeml[torch,trl,sentence-transformers,eval,hub]"]
vision-all = ["forgeml[vision,ultralytics,diffusers,onnx]"]
all = ["forgeml[text-all,vision-all,monitoring]"]
```

### 9.2 Lazy Import Strategy

All new backends MUST use lazy imports. The pattern is already established:
- Backend modules are imported in `_discover_backends()` (or auto-discovered)
- Heavy imports (`torch`, `transformers`, `ultralytics`, `diffusers`, etc.) happen inside `check_requirements()` and `train()` methods
- `forgeml.utils.imports.lazy_import()` is available for deferred imports

### 9.3 Install Error Messages

Each backend's `check_requirements()` returns False when deps are missing. The registry's `get_backend()` already provides:
```
Backend 'X' requirements not met. Install: pip install 'forgeml[X]'
```

This pattern extends naturally to new backends.

---

## 10. CLI Command Extensions

### 10.1 New Commands Summary

```
# Existing (unchanged)
forge train llm --config forge.yaml
forge convert gguf / quantize
forge serve llamacpp / ollama
forge chat
forge hardware
forge init
forge tensorboard

# NEW Phase 2
forge train --config forge.yaml          # Unified (dispatches by task type)
forge train vision --config forge.yaml   # Explicit vision training
forge train embedding --config forge.yaml

forge eval lm-eval --model PATH --tasks TASKS
forge eval perplexity --model PATH --test-file FILE
forge eval quant-compare --model PATH --quants LIST

forge publish hub --model PATH --repo REPO

forge export onnx --model PATH --output PATH
```

### 10.2 File Structure

```
cli/
    app.py              # Root app + create_app()
    train.py            # forge train (extend existing)
    eval.py             # NEW: forge eval
    publish.py          # NEW: forge publish
    export.py           # NEW: forge export
    convert.py          # Existing
    serve.py            # Existing
    chat.py             # Existing
    hardware.py         # Existing
    init_cmd.py         # Existing
    tensorboard.py      # Existing
    console.py          # Existing
    callbacks.py        # Existing
```

---

## 11. File Structure for New Modules

```
src/forgeml/
    backends/
        __init__.py
        base.py                    # BaseBackend, LLMBackend, VisionBackend (NEW)
        registry.py                # Updated with auto-discovery
        result.py
        callbacks.py
        rich_callback.py           # HF Trainer Rich callback
        progress.py                # NEW: Standalone Rich progress for non-HF backends
        unsloth.py                 # Existing
        trl.py                     # Existing + PPO/KTO/ORPO additions
        sentence_transformers.py   # NEW
        vision_classification.py   # NEW
        ultralytics.py             # NEW
        diffusers.py               # NEW
    tasks/
        __init__.py                # Import text + vision
        types.py
        registry.py
        text.py                    # Extended with code, rlhf, kto, orpo, embedding
        vision.py                  # NEW
    config/
        __init__.py
        models.py                  # Extended with new config sub-models
        loader.py
        defaults.py                # Extended with new task defaults
    data/
        __init__.py
        formats.py                 # Extended with new formats
        loader.py                  # Extended or split for vision
        processors.py              # Extended with new processors
        validation.py              # Extended for new formats
        vision_loader.py           # NEW: ImageFolder, YOLO data loading
        embedding_loader.py        # NEW: Triplet/pair data loading
    evaluation/                    # NEW module
        __init__.py
        base.py
        lm_eval.py
        perplexity.py
        results.py
    publishing/                    # NEW module
        __init__.py
        hub.py
        model_card.py
    export/                        # NEW module
        __init__.py
        base.py
        onnx.py
    cli/
        eval.py                    # NEW
        publish.py                 # NEW
        export.py                  # NEW
    # Everything else unchanged
```

---

## 12. Suggested Unit Tests

### 12.1 Backend Tests

```python
# tests/unit/test_backends_phase2.py

class TestTRLPPOBackend:
    def test_name(self):
        assert TRLPPOBackend().name == "trl-ppo"

    def test_supported_tasks(self):
        assert "text/rlhf" in TRLPPOBackend().supported_tasks

    def test_check_requirements(self):
        assert isinstance(TRLPPOBackend().check_requirements(), bool)

class TestTRLKTOBackend:
    def test_name(self):
        assert TRLKTOBackend().name == "trl-kto"

    def test_supported_tasks(self):
        assert "text/kto" in TRLKTOBackend().supported_tasks

class TestTRLORPOBackend:
    def test_name(self):
        assert TRLORPOBackend().name == "trl-orpo"

    def test_supported_tasks(self):
        assert "text/orpo" in TRLORPOBackend().supported_tasks

class TestSentenceTransformersBackend:
    def test_name(self):
        assert SentenceTransformersBackend().name == "sentence-transformers"

    def test_supported_tasks(self):
        tasks = SentenceTransformersBackend().supported_tasks
        assert "text/embedding" in tasks
        assert "text/retrieval" in tasks

    def test_not_llm_backend(self):
        assert not isinstance(SentenceTransformersBackend(), LLMBackend)

class TestVisionClassificationBackend:
    def test_name(self):
        assert VisionClassificationBackend().name == "transformers-vision"

    def test_supported_tasks(self):
        assert "vision/classification" in VisionClassificationBackend().supported_tasks

class TestUltralyticsBackend:
    def test_name(self):
        assert UltralyticsBackend().name == "ultralytics"

    def test_supported_tasks(self):
        tasks = UltralyticsBackend().supported_tasks
        assert "vision/object_detection" in tasks

class TestDiffusersBackend:
    def test_name(self):
        assert DiffusersBackend().name == "diffusers"

    def test_supported_tasks(self):
        assert "vision/generation" in DiffusersBackend().supported_tasks

class TestBackendRegistryPhase2:
    def test_auto_discovery_registers_new_backends(self):
        backends = list_backends()
        names = [b["name"] for b in backends]
        for expected in ["trl-ppo", "trl-kto", "trl-orpo",
                         "sentence-transformers", "transformers-vision",
                         "ultralytics", "diffusers"]:
            assert expected in names

    def test_get_for_task_embedding(self):
        backend = get_for_task("text/embedding")
        assert backend.name == "sentence-transformers"

    def test_get_for_task_vision_classification(self):
        backend = get_for_task("vision/classification")
        assert backend.name == "transformers-vision"
```

### 12.2 Task Registry Tests

```python
# tests/unit/test_tasks_phase2.py

class TestPhase2Tasks:
    def test_text_code_registered(self):
        info = get_task("text/code")
        assert info.default_backend == "unsloth"

    def test_text_rlhf_registered(self):
        info = get_task("text/rlhf")
        assert info.default_backend == "trl"

    def test_text_kto_registered(self):
        info = get_task("text/kto")
        assert "kto" in info.supported_formats

    def test_text_orpo_registered(self):
        info = get_task("text/orpo")
        assert "dpo" in info.supported_formats  # Same format

    def test_text_embedding_registered(self):
        info = get_task("text/embedding")
        assert "triplet" in info.supported_formats

    def test_vision_classification_registered(self):
        info = get_task("vision/classification")
        assert "imagefolder" in info.supported_formats

    def test_vision_object_detection_registered(self):
        info = get_task("vision/object_detection")
        assert info.default_backend == "ultralytics"

    def test_vision_generation_registered(self):
        info = get_task("vision/generation")
        assert info.default_backend == "diffusers"
```

### 12.3 Config Tests

```python
# tests/unit/test_config_phase2.py

class TestModelConfigPhase2:
    def test_reward_model_field(self):
        mc = ModelConfig(name="test", reward_model="reward-model-id")
        assert mc.reward_model == "reward-model-id"

    def test_num_labels_field(self):
        mc = ModelConfig(name="test", num_labels=10)
        assert mc.num_labels == 10

class TestTrainingConfigPhase2:
    def test_method_field(self):
        tc = TrainingConfig(method="ppo")
        assert tc.method == "ppo"

    def test_max_train_steps(self):
        tc = TrainingConfig(max_train_steps=1000)
        assert tc.max_train_steps == 1000

    def test_beta_field(self):
        tc = TrainingConfig(beta=0.2)
        assert tc.beta == 0.2

class TestEvaluationConfig:
    def test_defaults(self):
        ec = EvaluationConfig()
        assert ec.enabled is False
        assert ec.engine == "lm-eval"

class TestPublishingConfig:
    def test_defaults(self):
        pc = PublishingConfig()
        assert pc.hub_repo is None
        assert pc.private is True

class TestExportConfig:
    def test_defaults(self):
        ec = ExportConfig()
        assert ec.formats == []
        assert ec.onnx_opset == 17

class TestBackendValidatorPhase2:
    def test_accepts_new_backends(self):
        for backend in ("sentence-transformers", "ultralytics", "diffusers",
                        "transformers-vision", "trl-ppo", "trl-kto", "trl-orpo"):
            config = ForgeConfig(
                task=TaskConfig(type="text/chat"),
                model=ModelConfig(name="test"),
                backend=backend,
            )
            assert config.backend == backend

class TestDefaultsPhase2:
    def test_code_defaults(self):
        defaults = get_defaults("text/code")
        assert defaults["training"]["max_seq_length"] == 8192

    def test_embedding_defaults(self):
        defaults = get_defaults("text/embedding")
        assert defaults["lora"]["enabled"] is False

    def test_vision_classification_defaults(self):
        defaults = get_defaults("vision/classification")
        assert defaults["training"]["epochs"] == 20
```

### 12.4 Data Format Tests

```python
# tests/unit/test_data_phase2.py

class TestPhase2DataFormats:
    def test_triplet_columns(self):
        cols = get_required_columns("triplet")
        assert "anchor" in cols
        assert "positive" in cols
        assert "negative" in cols

    def test_kto_columns(self):
        cols = get_required_columns("kto")
        assert "prompt" in cols
        assert "completion" in cols
        assert "label" in cols

    def test_code_alpaca_columns(self):
        cols = get_required_columns("code_alpaca")
        assert "instruction" in cols
        assert "output" in cols

    def test_scored_pair_columns(self):
        cols = get_required_columns("scored_pair")
        assert "sentence1" in cols
        assert "score" in cols
```

### 12.5 Evaluation Tests

```python
# tests/unit/test_evaluation.py

class TestEvalResult:
    def test_create(self):
        result = EvalResult(scores={"hellaswag": 0.75})
        assert result.scores["hellaswag"] == 0.75

class TestLMEvalEvaluator:
    def test_check_requirements(self):
        evaluator = LMEvalEvaluator()
        assert isinstance(evaluator.check_requirements(), bool)

class TestPerplexityEvaluator:
    def test_parse_output(self):
        output = "Final estimate: PPL = 5.1234 +/- 0.012"
        ppl = _parse_perplexity_output(output)
        assert abs(ppl - 5.1234) < 0.001
```

### 12.6 Publishing Tests

```python
# tests/unit/test_publishing.py

class TestModelCard:
    def test_generate_model_card(self):
        config = PublishingConfig(hub_repo="test/model")
        card = generate_model_card(config, train_result=None)
        assert "# test/model" in card or "test/model" in card

class TestHubPublish:
    @patch("forgeml.publishing.hub.HfApi")
    def test_publish_creates_repo(self, mock_api):
        config = PublishingConfig(hub_repo="test/model")
        publish_to_hub("./output", "test/model", config)
        mock_api.return_value.upload_folder.assert_called_once()
```

### 12.7 ONNX Export Tests

```python
# tests/unit/test_export.py

class TestONNXExporter:
    def test_check_requirements(self):
        exporter = ONNXExporter()
        assert isinstance(exporter.check_requirements(), bool)
```

---

## 13. Implementation Priority and Dependencies

### Phase 2A: Extended Text (Lower risk, builds on existing patterns)
1. **TRL RLHF/PPO/KTO/ORPO backends** — Extends existing TRL backend pattern
2. **text/code task** — Trivial, just new task + format registration
3. **sentence-transformers backend** — New backend, follows BaseBackend pattern
4. **Config extensions** — Required by all above
5. **lm-eval-harness integration** — Independent module
6. **HuggingFace Hub publishing** — Independent module
7. **GGUF perplexity benchmarking** — Extends existing llama.cpp integration

### Phase 2B: Vision (Higher complexity, new modality)
1. **VisionBackend base class** — Foundation for all vision backends
2. **Vision classification (HF ViT)** — Uses HF Trainer, lowest vision risk
3. **Ultralytics YOLO backend** — Custom training API, medium complexity
4. **Diffusers backend** — Custom training loop, highest complexity
5. **Vision data loading** — ImageFolder, YOLO txt format
6. **ONNX export** — Independent module, useful for all modalities

### Cross-cutting (do first)
1. Backend auto-discovery refactor
2. Backend validator dynamic check
3. `forge train` unified command
4. `ForgeProgressDisplay` for non-HF backends
5. New config sub-models (EvaluationConfig, PublishingConfig, ExportConfig)

---

## 14. Risk Areas and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Ultralytics AGPL license | Legal concern for MIT project | Document clearly; optional dep only; never bundle |
| Diffusers training loop complexity | High implementation effort | Start with LoRA only; defer DreamBooth/textual inversion |
| PPO reward model requirement | Adds config complexity | Make reward_model optional; support reward-free PPO via TRL |
| Non-HF backend progress display | UX inconsistency | `ForgeProgressDisplay` as standalone Rich progress |
| Growing pyproject.toml dep groups | User confusion | Clear docs; `forge deps check` command |
| Config model explosion | Backward compat | Keep new fields optional with defaults; use `extra="allow"` judiciously |
| Test coverage for GPU-only code | Hard to test in CI | Mock-based tests for logic; integration tests only with GPU |
