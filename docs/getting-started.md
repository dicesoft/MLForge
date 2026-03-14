# Getting Started

## Installation

### Prerequisites

- Python 3.10+
- Git
- NVIDIA GPU + CUDA toolkit (optional, for GPU training; CPU/MPS fallback available)

### Install from Source (Pre-release)

ForgeML is not yet published to PyPI. Install from source:

```bash
git clone https://github.com/DiceSoft/ForgeML.git
cd ForgeML

# Base install with dev tools
pip install -e ".[dev]"

# Or install with specific backend extras:
pip install -e ".[unsloth]"     # Unsloth (fastest for single GPU)
pip install -e ".[trl]"         # TRL (most flexible)
pip install -e ".[torchtune]"   # torchtune (PyTorch native)
pip install -e ".[axolotl]"     # Axolotl (multi-GPU / DeepSpeed / FSDP)
pip install -e ".[vision]"      # Vision models
pip install -e ".[ultralytics]" # Object detection (YOLO)
pip install -e ".[diffusion]"   # Image generation (Diffusers)
pip install -e ".[audio]"       # Audio models (Whisper, classification)
pip install -e ".[multimodal]"  # Multimodal VLM (LLaVA)
pip install -e ".[ml]"          # Classical ML (sklearn, XGBoost, LightGBM)
pip install -e ".[monitoring]"  # Monitoring (TensorBoard)
pip install -e ".[eval]"        # Model evaluation
pip install -e ".[onnx]"        # ONNX export

# Or install everything
pip install -e ".[all]"
```

### Optional Dependencies

| Extra | Includes | Use Case |
|-------|----------|----------|
| `torch` | torch, transformers, datasets, accelerate, peft | Core ML dependencies |
| `unsloth` | unsloth, trl, bitsandbytes | Fast GPU training |
| `trl` | trl | General training backend |
| `vision` | torchvision, timm, Pillow | Vision classification |
| `ultralytics` | ultralytics | Object detection (YOLO) |
| `diffusion` | diffusers, accelerate, peft, Pillow | Image generation (LoRA/DreamBooth) |
| `embeddings` | sentence-transformers | Text embedding training |
| `eval` | lm-eval | LLM evaluation benchmarks |
| `onnx` | optimum, onnxruntime | ONNX model export |
| `hub` | huggingface-hub | HuggingFace Hub publishing |
| `audio` | librosa, soundfile | Audio data loading |
| `multimodal` | Pillow, datasets | Multimodal VLM data |
| `tabular` | scikit-learn, pandas | Classical ML (sklearn) |
| `xgboost` | xgboost | XGBoost backend |
| `lightgbm` | lightgbm | LightGBM backend |
| `catboost` | catboost | CatBoost backend |
| `timeseries` | prophet | Time series (Prophet) |
| `ml` | scikit-learn, pandas, xgboost, lightgbm | All classical ML |
| `optuna` | optuna | Hyperparameter search |
| `augmentation` | albumentations, audiomentations | Data augmentation |
| `nlpaug` | nlpaug | Text augmentation |
| `dvc` | dvc | Data versioning |
| `cleanlab` | cleanlab | Data quality validation |
| `monitoring` | tensorboard, setuptools<82 | Training visualization |
| `torchtune` | torchtune | Torchtune training backend |
| `axolotl` | axolotl | Axolotl training backend (DeepSpeed/FSDP) |
| `coreml` | coremltools | CoreML export (macOS) |
| `tflite` | tensorflow, tf2onnx, onnx | TFLite export |
| `vllm` | vllm | vLLM high-throughput serving |
| `gradio` | gradio | Gradio web demo interface |
| `docs` | mkdocs-material | Documentation site generation |
| `dev` | pytest, ruff, mypy | Development tools |

## Your First Training Run

### 1. Initialize a Project

```bash
forge init my-llm-project --template text/chat
cd my-llm-project
```

This creates a `forge.yaml` configuration file with sensible defaults.

### 2. Edit Configuration

Open `forge.yaml` and adjust settings:

```yaml
task:
  type: text/chat

model:
  name: unsloth/Llama-3.2-1B-Instruct

dataset:
  name: mlabonne/guanaco-llama2-1k

training:
  epochs: 3
  batch_size: 4
  learning_rate: 2e-4
  max_seq_length: 2048

lora:
  enabled: true
  rank: 16
  alpha: 32

output:
  dir: ./output
```

### 3. Train

```bash
forge train llm --config forge.yaml
```

### 4. Check Hardware

```bash
forge hardware
```

### 5. Convert and Serve

```bash
# Convert to GGUF for efficient inference
forge convert gguf --model ./output

# Interactive chat
forge chat --model ./output/model.gguf

# Or serve via HTTP API
forge serve llamacpp --model ./output/model.gguf
```

---

## Configuration Reference

ForgeML uses YAML configuration files validated with Pydantic v2. The default config file is `forge.yaml`.

### Configuration Structure

```yaml
# Required: Task type (modality/subtask)
task:
  type: "text/chat"  # See supported task types below

# Required: Model configuration
model:
  name: "unsloth/llama-3-8b-bnb-4bit"  # Hugging Face model ID or path
  quantization: "4bit"                  # 4bit, 8bit, or null
  dtype: null                           # bfloat16, float16, null
  trust_remote_code: false              # Allow custom model code
  max_seq_length: null                  # Override model's max length

# Optional: LoRA configuration
lora:
  enabled: true
  rank: 16                              # LoRA rank (r)
  alpha: 32                             # LoRA alpha
  target_modules:                       # Modules to apply LoRA to
    - q_proj
    - k_proj
    - v_proj
    - o_proj
  dropout: 0.0                          # LoRA dropout rate

# Required: Training hyperparameters
training:
  epochs: 3
  batch_size: 4
  learning_rate: 2.0e-4
  max_seq_length: 2048
  gradient_accumulation_steps: 4
  warmup_steps: 10
  weight_decay: 0.01
  lr_scheduler: "cosine"                # linear, cosine, constant
  fp16: false                           # Use FP16 training
  bf16: false                           # Use BF16 training
  seed: 42
  eval_strategy: "steps"                # Evaluation strategy: steps, epoch, no
  eval_steps: 500                       # Evaluate every N steps (when eval_strategy=steps)

# Required: Dataset configuration
dataset:
  path: "./data/train.jsonl"            # Local path or null
  name: "philschmid/dolly-15k-oai-style"  # Hugging Face dataset or null
  format: "chatml"                      # chatml, alpaca, dpo_pairs, completion, image_folder
  split: "train"
  columns: null                         # Column mapping for custom formats
  max_samples: null                     # Limit total samples loaded
  streaming: false                      # Stream dataset instead of downloading
  min_per_class: null                   # Minimum samples per class (vision)
  num_classes: null                     # Limit number of classes (vision)
  val_split: 0.1                        # Fraction for validation split (vision)
  test_split: 0.0                       # Fraction for test split (vision)

# Optional: Output configuration
output:
  dir: "./output"
  save_steps: 100                       # Save checkpoint every N steps
  save_total_limit: 3                   # Keep only N recent checkpoints
  push_to_hub: false

# Optional: Monitoring configuration
monitoring:
  tensorboard: true
  log_dir: null                         # Default: output_dir/logs
  log_steps: 10                         # Log every N steps

# Optional: Backend selection
backend: "auto"                         # auto, unsloth, trl, torchtune, axolotl

# Optional: Backend-specific configuration passthrough
backend_config: {}                      # Arbitrary keys forwarded to the backend

# Optional: LLaMA.cpp conversion settings
llamacpp:
  convert: false                        # Auto-convert after training
  convert_type: "f16"
  quantize: false                       # Auto-quantize after conversion
  quant_type: "q4_k_m"
  output_dir: null

# Optional: Ollama integration
ollama:
  create: false                         # Auto-create Ollama model
  model_name: null
  template: null                        # chatml, llama, llama3, mistral
```

### Supported Task Types

| Task Type | Description |
|-----------|-------------|
| `text/chat` | Conversational fine-tuning (ChatML format) |
| `text/instruction` | Instruction following (Alpaca format) |
| `text/dpo` | Direct Preference Optimization (DPO pairs) |
| `text/completion` | Text completion training |
| `text/rlhf` | Reinforcement Learning from Human Feedback (PPO) |
| `text/kto` | Kahneman-Tversky Optimization |
| `text/orpo` | Odds Ratio Preference Optimization |
| `text/code` | Code fine-tuning |
| `text/embedding` | Sentence embedding training |
| `text/ner` | Named entity recognition (token classification) |
| `text/summarization` | Text summarization |
| `text/translation` | Machine translation |
| `text/qa` | Question answering (extractive) |
| `vision/classification` | Image classification (HuggingFace/timm) |
| `vision/object_detection` | Object detection (Ultralytics/YOLO) |
| `vision/generation` | Image generation (Diffusers LoRA/DreamBooth) |
| `audio/asr` | Automatic speech recognition (Whisper) |
| `audio/classification` | Audio classification (HuggingFace) |
| `multimodal/vlm` | Vision-language model fine-tuning (LLaVA) |
| `tabular/classification` | Tabular classification (sklearn/XGBoost/LightGBM/CatBoost) |
| `tabular/regression` | Tabular regression |
| `tabular/timeseries` | Time series forecasting (Prophet) |

### Template Configs

Pre-configured templates are available for all task types. Generate them with:

```bash
forge init my-project --template <template-name>
```

See [Data Formats](data-formats.md) for details on the expected data format for each task type.

See the [CLI Reference](cli-reference.md) for all available commands.
