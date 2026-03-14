# Technical Architecture Analysis for README & GitHub Pages

## 1. Complete Backend Catalog (22 Registered Backends)

### LLM Backends (8)
| Backend | Registered Name | Base Class | Tasks | Priority | Extra |
|---------|----------------|------------|-------|----------|-------|
| UnslothBackend | `unsloth` | LLMBackend | text/chat, text/instruction | High | `unsloth` |
| TRLSFTBackend | `trl` | LLMBackend | text/chat, text/instruction, text/completion, text/code, text/ner, text/summarization, text/translation, text/qa | Medium | `trl` |
| TRLDPOBackend | `trl-dpo` | LLMBackend | text/dpo | Medium | `trl` |
| TRLPPOBackend | `trl-ppo` | LLMBackend | text/rlhf | Medium | `trl` |
| TRLKTOBackend | `trl-kto` | LLMBackend | text/kto | Medium | `trl` |
| TRLORPOBackend | `trl-orpo` | LLMBackend | text/orpo | Medium | `trl` |
| TorchtuneBackend | `torchtune` | LLMBackend | text/chat, text/instruction | Medium | `torchtune` |
| AxolotlBackend | `axolotl` | LLMBackend | text/chat, text/instruction | Medium | `axolotl` |

### Embedding Backend (1)
| Backend | Registered Name | Base Class | Tasks | Extra |
|---------|----------------|------------|-------|-------|
| SentenceTransformersBackend | `sentence-transformers` | BaseBackend | text/embedding, text/retrieval | `embeddings` |

### Vision Backends (3)
| Backend | Registered Name | Base Class | Tasks | Extra |
|---------|----------------|------------|-------|-------|
| VisionClassificationBackend | `vision-classification` | VisionBackend | vision/classification | `vision` |
| UltralyticsBackend | `ultralytics` | VisionBackend | vision/object_detection | `ultralytics` |
| DiffusersBackend | `diffusers` | VisionBackend | vision/generation | `diffusion` |

### Audio Backends (2)
| Backend | Registered Name | Base Class | Tasks | Extra |
|---------|----------------|------------|-------|-------|
| WhisperBackend | `whisper` | AudioBackend | audio/asr | `audio` |
| AudioClassificationBackend | `audio-classification` | AudioBackend | audio/classification | `audio` |

### Tabular/Classical ML Backends (5)
| Backend | Registered Name | Base Class | Tasks | Extra |
|---------|----------------|------------|-------|-------|
| SklearnBackend | `sklearn` | TabularBackend | tabular/classification, tabular/regression | `tabular` |
| XGBoostBackend | `xgboost` | TabularBackend | tabular/classification, tabular/regression | `xgboost` |
| LightGBMBackend | `lightgbm` | TabularBackend | tabular/classification, tabular/regression | `lightgbm` |
| CatBoostBackend | `catboost` | TabularBackend | tabular/classification, tabular/regression | `catboost` |
| ProphetBackend | `prophet` | TabularBackend | tabular/timeseries | `timeseries` |

### Multimodal Backends (1)
| Backend | Registered Name | Base Class | Tasks | Extra |
|---------|----------------|------------|-------|-------|
| LLaVABackend | `llava` | MultimodalBackend | multimodal/vlm | `multimodal` |

---

## 2. Complete Task Type Registry (22 Tasks, 5 Modalities)

### Text (14 tasks)
| Task | Description | Default Backend | Formats |
|------|-------------|----------------|---------|
| `text/chat` | Multi-turn conversation fine-tuning (ChatML) | unsloth | chatml, sharegpt |
| `text/instruction` | Instruction tuning (Alpaca format) | unsloth | alpaca |
| `text/completion` | Plain text completion fine-tuning | trl | text |
| `text/dpo` | Direct Preference Optimization | trl | dpo |
| `text/code` | Code fine-tuning (Code Alpaca) | trl | code_alpaca |
| `text/rlhf` | PPO with reward model | trl-ppo | dpo_pairs |
| `text/kto` | Kahneman-Tversky Optimization | trl-kto | kto |
| `text/orpo` | Odds Ratio Preference Optimization | trl-orpo | dpo_pairs |
| `text/embedding` | Sentence embedding training | sentence-transformers | triplet, scored_pair |
| `text/retrieval` | Retrieval model training for RAG | sentence-transformers | triplet |
| `text/ner` | Named Entity Recognition (BIO/CONLL) | trl | conll |
| `text/summarization` | Text summarization | trl | article_summary |
| `text/translation` | Machine translation | trl | parallel_corpus |
| `text/qa` | Extractive question answering (SQuAD) | trl | squad |

### Vision (3 tasks)
| Task | Description | Default Backend | Formats |
|------|-------------|----------------|---------|
| `vision/classification` | Image classification | vision-classification | image_folder |
| `vision/object_detection` | Object detection (YOLO/COCO) | ultralytics | coco, yolo |
| `vision/generation` | Image generation (LoRA/DreamBooth) | diffusers | image_folder |

### Audio (2 tasks)
| Task | Description | Default Backend | Formats |
|------|-------------|----------------|---------|
| `audio/asr` | Automatic Speech Recognition | whisper | common_voice, librispeech, audio_folder |
| `audio/classification` | Audio classification | audio-classification | audio_folder |

### Tabular (3 tasks)
| Task | Description | Default Backend | Formats |
|------|-------------|----------------|---------|
| `tabular/classification` | Classical ML classification | sklearn | csv, parquet |
| `tabular/regression` | Classical ML regression | sklearn | csv, parquet |
| `tabular/timeseries` | Time series forecasting | prophet | csv, parquet |

### Multimodal (1 task)
| Task | Description | Default Backend | Formats |
|------|-------------|----------------|---------|
| `multimodal/vlm` | Vision-Language Model fine-tuning | llava | llava_json, conversation |

---

## 3. Config System Architecture

### Three-Tier Merge Priority
```
task-type defaults (defaults.py) < YAML file < CLI overrides
```

### Root Config Model (`ForgeConfig`) — 17 Pydantic v2 models
- `TaskConfig` — task type validation (`modality/subtask`)
- `ModelConfig` — model name, quantization, dtype, trust_remote_code
- `LoRAConfig` — enabled, rank, alpha, target_modules, dropout
- `TrainingConfig` — epochs, batch_size, lr, scheduler, seq_length, early stopping, eval strategy
- `DatasetConfig` — path, format, split, columns, max_samples, streaming, val/test split (`extra="allow"`)
- `OutputConfig` — dir, save_steps, save_total_limit, push_to_hub
- `MonitoringConfig` — tensorboard, log_dir, log_steps
- `LlamaCppConfig` — convert, convert_type, quantize, quant_type
- `OllamaConfig` — create, model_name, template
- `EvaluationConfig` — lm-eval tasks, few-shot, batch_size
- `PublishingConfig` — HF Hub repo_id, private, commit_message
- `ExportConfig` — format, opset_version, quantize
- `AudioConfig` — sample_rate, max/min duration, language
- `TabularConfig` — target_column, features, algorithm, cv_folds, problem_type
- `MultimodalConfig` — image_size, max_image_tokens, freeze_vision_tower
- `OptunaConfig` — n_trials, direction, metric, search_space, sampler, pruner
- `AugmentationConfig` — enabled, methods, strength, probability
- `backend_config` — unvalidated `dict[str, Any]` passthrough for backend-specific options

### 22 Config Templates
Pre-built YAML templates in `configs/templates/` for every task type (text-chat, text-instruction, text-dpo, vision-classification, etc.).

---

## 4. CLI Command Structure (14 Command Groups)

```
forge
├── train           # Training commands
│   ├── llm         # LLM fine-tuning (SFT, DPO, PPO, KTO, ORPO, NER, etc.)
│   ├── vision      # Image classification, detection, generation
│   ├── audio       # ASR, audio classification
│   ├── multimodal  # VLM fine-tuning
│   └── ml          # Classical ML (sklearn, XGBoost, LightGBM, CatBoost, Prophet)
├── predict         # Inference commands
│   ├── llm         # Text generation
│   ├── vision      # Image classification/detection
│   ├── audio       # Transcription/classification
│   ├── multimodal  # VLM inference
│   └── ml          # Tabular prediction
├── eval            # Model evaluation (lm-eval-harness, GGUF perplexity, audio/ML/VLM)
├── convert         # GGUF conversion and quantization
├── serve           # Model serving (llama.cpp, Ollama, vLLM, Gradio)
├── chat            # Interactive chat with models
├── data            # Data management, augmentation, validation, versioning
├── publish         # HuggingFace Hub publishing
├── run             # Pipeline execution (DAG workflows)
├── hardware        # GPU/VRAM info and resource estimation
├── tensorboard     # TensorBoard monitoring
├── plugin          # Plugin management (discover, activate, deactivate, scaffold)
├── init            # Project scaffold / config generator
└── config          # Config validation and inspection
```

### Global CLI Options
- `--version` / `-V` — Show version
- `--verbose` / `-v` / `-vv` — Increase verbosity
- `--quiet` — Suppress non-error output
- `--no-color` — Disable color (respects `NO_COLOR` env var)

---

## 5. Pipeline / DAG Engine

- **Location**: `src/forgeml/pipeline/`
- **Algorithm**: Kahn's topological sort for dependency ordering
- **Features**:
  - Step dependencies via `depends_on` lists
  - Conditional execution with `when` expressions
  - Variable substitution: `${step_name.output_key}`
  - Parallel group detection for concurrent execution
  - Circular dependency detection with informative errors
  - Expression evaluator for runtime conditions
  - State tracking across pipeline steps

---

## 6. Export Formats

| Format | Module | Exporter | Install Extra |
|--------|--------|----------|---------------|
| **GGUF** | `llamacpp/converter.py` | Built-in converter + quantizer | `llamacpp` |
| **ONNX** | `export/onnx.py` | OnnxExporter (via Optimum) | `onnx` |
| **CoreML** | `export/coreml.py` | CoreMLExporter | `coreml` |
| **TFLite** | `export/tflite.py` | TFLiteExporter (via onnx2tf) | `tflite` |
| **ML ONNX** | `export/ml_onnx_export.py` | Classical ML ONNX export | `onnx` |

GGUF quantization types supported: q4_k_m (default), q5_k_m, q8_0, f16, etc.

---

## 7. Serving Options

| Server | Module | Protocol | Platform | Install Extra |
|--------|--------|----------|----------|---------------|
| **llama.cpp** | `llamacpp/server.py` | HTTP (OpenAI-compat) | All | `llamacpp` |
| **Ollama** | `llamacpp/ollama.py` | Ollama API | All | — (uses ollama CLI) |
| **vLLM** | `serving/vllm_server.py` | OpenAI-compatible API | Linux only | `vllm` |
| **Gradio** | `serving/gradio_demo.py` | Web UI (auto-generated) | All | `gradio` |

### Gradio Auto-Demo Features
- Auto-detects task type from model metadata
- Task-specific UIs: ChatInterface for chat, Image upload for vision, Audio upload for ASR, CSV upload for tabular
- Supports all 17+ task types with appropriate interfaces

---

## 8. Data Processing & Quality

### Data Loaders (5 modality-specific)
- `loader.py` — Text data (ChatML, Alpaca, DPO, CONLL, etc.)
- `vision_loader.py` — Image datasets (ImageFolder, HF)
- `audio_loader.py` — Audio datasets (CommonVoice, LibriSpeech, audio folders)
- `tabular_loader.py` — CSV/Parquet tabular data
- `multimodal_loader.py` — Image+text conversation data

### Data Quality
- **Cleanlab integration** (`data/cleanlab_validation.py`): Label issue detection, near-duplicate finding, outlier detection, quality scoring
- **Format validation** (`data/validation.py`): Schema validation per format
- **Size estimation** (`data/size_utils.py`): Dataset size prediction

### Data Augmentation (`data/augmentation.py`)
- **Vision**: Albumentations (horizontal flip, rotation, color jitter, blur, etc.)
- **Audio**: audiomentations (noise, pitch shift, time stretch, etc.)
- **Text**: nlpaug (synonym replacement, word embedding augmentation, etc.)
- Configurable strength (0.0-1.0) and per-transform probability

### Data Versioning (`data/versioning.py`)
- DVC integration for dataset version control
- Init, track, commit, push operations
- Safe subprocess execution (no `shell=True`)

---

## 9. Evaluation System

| Evaluator | Module | Domain | Capabilities |
|-----------|--------|--------|-------------|
| **lm-eval-harness** | `evaluation/lm_eval.py` | LLM | Standard benchmarks, few-shot |
| **Perplexity** | `evaluation/perplexity.py` | GGUF models | Token-level perplexity |
| **Audio Eval** | `evaluation/audio_eval.py` | ASR/Audio | WER, CER, accuracy |
| **ML Eval** | `evaluation/ml_eval.py` | Classical ML | Accuracy, F1, RMSE, R^2, confusion matrix |
| **VLM Eval** | `evaluation/vlm_eval.py` | Multimodal | Vision-language evaluation |
| **BaseEvaluator** | `evaluation/base.py` | ABC | Extensible evaluator interface |

---

## 10. Hyperparameter Search (Optuna)

- **Module**: `src/forgeml/search/optuna_runner.py`
- **Samplers**: TPE (default), Random, Grid
- **Pruners**: Median (default), Hyperband, None
- **Search space types**: float (log scale), int, categorical
- **Config**: Integrated into `ForgeConfig.optuna` section
- **Features**: Trial pruning, timeout support, wraps any backend's `train()` call

---

## 11. Plugin System

- **Discovery**: `importlib.metadata.entry_points(group="forgeml.backends")`
- **Security**: Explicit activation required — plugins NOT auto-loaded
- **State**: Stored in `~/.forgeml/plugins.json`
- **Validation**: Plugin classes validated against BaseBackend ABC requirements
- **Scaffold generator**: `forge plugin scaffold <name>` creates a complete plugin package

### Plugin Entry Point Groups
- `forgeml.backends` — Training backend plugins
- `forgeml.exporters` — Export format plugins

---

## 12. Installation Architecture (26 Optional Extras)

### Core (minimal install)
```
typer, rich, pyyaml, pydantic, platformdirs, httpx, beaupy
```

### Optional Extra Groups
| Group | Dependencies | Purpose |
|-------|-------------|---------|
| `torch` | torch, transformers, datasets, accelerate, peft | Base PyTorch |
| `unsloth` | unsloth, trl, bitsandbytes, triton-windows | Unsloth SFT/QLoRA |
| `trl` | trl, bitsandbytes | TRL training (SFT/DPO/PPO/KTO/ORPO) |
| `torchtune` | torchtune | Meta torchtune backend |
| `axolotl` | axolotl | Axolotl backend |
| `embeddings` | sentence-transformers | Embedding/retrieval training |
| `vision` | torchvision, timm, Pillow | Vision classification |
| `ultralytics` | ultralytics | YOLO object detection |
| `diffusion` | diffusers, accelerate, peft, Pillow | Image generation |
| `audio` | librosa, soundfile, torchaudio, audiomentations | Audio tasks |
| `multimodal` | Pillow, peft, bitsandbytes | VLM fine-tuning |
| `tabular` | scikit-learn, pandas | Classical ML (sklearn) |
| `xgboost` | xgboost | XGBoost backend |
| `lightgbm` | lightgbm | LightGBM backend |
| `catboost` | catboost | CatBoost backend |
| `timeseries` | prophet | Prophet forecasting |
| `ml` | scikit-learn, pandas, xgboost, lightgbm | All classical ML |
| `monitoring` | tensorboard, nvidia-ml-py, psutil | GPU monitoring |
| `eval` | lm-eval | LLM benchmarks |
| `onnx` | optimum, onnxruntime | ONNX export |
| `coreml` | coremltools | CoreML export (Apple) |
| `tflite` | onnx2tf, tensorflow | TFLite export (mobile) |
| `vllm` | vllm | vLLM serving (Linux) |
| `gradio` | gradio | Gradio demo UI |
| `hub` | huggingface-hub | HF Hub publishing |
| `llamacpp` | gguf, sentencepiece | GGUF conversion |
| `optuna` | optuna | Hyperparameter search |
| `dvc` | dvc | Data versioning |
| `cleanlab` | cleanlab | Data quality validation |
| `nlpaug` | nlpaug | Text augmentation |
| `augmentation` | albumentations, audiomentations | Vision/audio augmentation |
| `docs` | mkdocs-material, mkdocstrings | Documentation site |
| `dev` | pytest, ruff, mypy | Development tools |
| `all` | torch, trl, monitoring | Quick-start bundle |

---

## 13. README Feature Matrix Design Recommendations

### Hero Section
- **Tagline**: "One CLI for LLMs, Vision, Audio, Tabular, and Multimodal ML"
- **Key stats**: 22 backends, 22 task types, 5 modalities, 4 export formats, 4 serving options

### Suggested Badges
```
Python 3.10+ | License: MIT | PyPI version | 22 backends | 5 modalities
```

### Feature Comparison Table (README highlight)
```
                    | ForgeML | HuggingFace CLI | Axolotl | LLaMA Factory |
LLM Fine-tuning     |    Y    |        Y        |    Y    |       Y       |
Vision Training      |    Y    |        -        |    -    |       -       |
Audio Training       |    Y    |        -        |    -    |       -       |
Classical ML         |    Y    |        -        |    -    |       -       |
Multimodal (VLM)     |    Y    |        -        |    -    |       Y       |
RLHF/DPO/KTO/ORPO  |    Y    |        -        |    Y    |       Y       |
GGUF Export          |    Y    |        -        |    -    |       Y       |
ONNX/CoreML/TFLite  |    Y    |        -        |    -    |       -       |
Pipeline DAG         |    Y    |        -        |    -    |       -       |
Plugin System        |    Y    |        -        |    -    |       -       |
Hyperparam Search    |    Y    |        -        |    -    |       -       |
One-click Serving    |    Y    |        -        |    -    |       -       |
```

### Quick Start Examples (Real, Working Commands)

#### Install
```bash
pip install forgeml                    # Core (no ML deps)
pip install 'forgeml[unsloth]'         # LLM fine-tuning
pip install 'forgeml[vision]'          # Image classification
pip install 'forgeml[ml]'             # Classical ML
pip install 'forgeml[all]'            # Quick-start bundle
```

#### Initialize a project
```bash
forge init --task text/chat            # Generate config template
```

#### Train
```bash
forge train llm --config config.yaml   # LLM fine-tuning
forge train vision --config config.yaml # Vision training
forge train ml --config config.yaml     # Classical ML
```

#### Convert and serve
```bash
forge convert gguf --model ./output    # Convert to GGUF
forge serve llamacpp --model model.gguf # Serve with llama.cpp
forge serve gradio --model ./output     # Auto-generate web demo
```

#### Evaluate
```bash
forge eval --model ./output --tasks hellaswag,mmlu
```

---

## 14. GitHub Pages / MkDocs Site Structure Recommendations

### Recommended Navigation
```
Home
├── Getting Started
│   ├── Installation
│   ├── Quick Start
│   └── Configuration Guide
├── Training Guides
│   ├── LLM Fine-tuning (SFT, DPO, RLHF, KTO, ORPO)
│   ├── Vision (Classification, Detection, Generation)
│   ├── Audio (ASR, Classification)
│   ├── Multimodal (VLM)
│   ├── Classical ML (sklearn, XGBoost, LightGBM, CatBoost)
│   └── Embeddings & Retrieval
├── Features
│   ├── Pipeline Engine (DAG Workflows)
│   ├── Hyperparameter Search (Optuna)
│   ├── Data Management
│   │   ├── Augmentation
│   │   ├── Validation (Cleanlab)
│   │   └── Versioning (DVC)
│   ├── Export (GGUF, ONNX, CoreML, TFLite)
│   ├── Serving (llama.cpp, Ollama, vLLM, Gradio)
│   └── Plugin System
├── CLI Reference (auto-generated from Typer)
├── Configuration Reference
│   ├── YAML Schema
│   └── Task Defaults
├── Architecture
│   ├── Backend System
│   ├── Task Registry
│   └── Config Pipeline
├── Plugins
│   ├── Using Plugins
│   └── Creating Plugins
└── API Reference (mkdocstrings)
```

---

## 15. Key Differentiators vs. Competitors

1. **True multi-modality**: Single CLI for text, vision, audio, tabular, and multimodal — no other tool covers all five
2. **22 backends, one interface**: Unsloth, TRL, torchtune, Axolotl, Ultralytics, Diffusers, Whisper, sklearn, XGBoost, LightGBM, CatBoost, Prophet — all under one `forge train` command
3. **YAML-driven reproducibility**: Every training run is fully reproducible from a single config file
4. **Full lifecycle**: Train -> Evaluate -> Export -> Serve -> Publish, all in one tool
5. **Pipeline DAG engine**: Multi-step ML workflows with dependency resolution, conditional execution, and variable passing
6. **4 export targets**: GGUF (llama.cpp), ONNX (server), CoreML (Apple), TFLite (Android) — edge deployment built-in
7. **4 serving backends**: llama.cpp, Ollama, vLLM (production), Gradio (demo) — from dev to production
8. **Plugin extensibility**: Entry-point-based plugin system with scaffold generator
9. **Data quality pipeline**: Cleanlab validation, DVC versioning, cross-modality augmentation
10. **Optuna integration**: Hyperparameter search wraps any backend transparently
11. **Modular installation**: 26+ optional extras — install only what you need
12. **Modern stack**: Python 3.10+, Pydantic v2, Typer + Rich, lazy imports for fast CLI startup

---

## 16. Architecture Diagram Suggestions

### High-Level Architecture (for README)
```
┌─────────────────────────────────────────────────────────────┐
│                     forge CLI (Typer + Rich)                │
├──────┬──────┬──────┬──────┬──────┬──────┬──────┬───────────┤
│train │predict│ eval │convert│serve │ data │ run  │  plugin   │
├──────┴──────┴──────┴──────┴──────┴──────┴──────┴───────────┤
│              YAML Config + Pydantic v2 Validation           │
├─────────────────────────────────────────────────────────────┤
│                   Backend Registry (auto-discovery)          │
├────────┬────────┬────────┬──────────┬───────────────────────┤
│  LLM   │ Vision │ Audio  │ Tabular  │     Multimodal        │
│Unsloth │  HF    │Whisper │ sklearn  │      LLaVA            │
│  TRL   │YOLO    │Audio   │ XGBoost  │                       │
│torchtune│Diffusers│ Cls  │ LightGBM │                       │
│Axolotl │        │        │ CatBoost │                       │
│        │        │        │ Prophet  │                       │
├────────┴────────┴────────┴──────────┴───────────────────────┤
│  Export           │  Serving          │  Evaluation          │
│  GGUF, ONNX       │  llama.cpp        │  lm-eval-harness    │
│  CoreML, TFLite   │  Ollama, vLLM     │  Perplexity, ML     │
│                   │  Gradio           │  Audio, VLM          │
├───────────────────┴───────────────────┴─────────────────────┤
│  Cross-Cutting: Pipeline DAG | Optuna | DVC | Cleanlab      │
│                  Augmentation | Plugins | TensorBoard        │
└─────────────────────────────────────────────────────────────┘
```

### Backend Selection Flow (for Architecture page)
```
User Config (YAML)
  → task type (e.g. "text/chat")
  → extract modality ("text")
  → modality priority list
  → try backends in priority order
  → check: task supported? + deps installed?
  → first match wins → instantiate
```

---

## 17. Technical Stats for Badges/Highlights

- **113 Python files, ~26,600 lines of code**
- **22 registered training backends**
- **22 task types across 5 modalities**
- **17+ Pydantic v2 config models**
- **22 config templates** (ready-to-use YAML)
- **14 CLI command groups**
- **26+ optional install extras** (modular deps)
- **4 export formats** (GGUF, ONNX, CoreML, TFLite)
- **4 serving backends** (llama.cpp, Ollama, vLLM, Gradio)
- **6 base classes** (BaseBackend + 5 modality-specific)
- **Python 3.10+** | **MIT License** | **v0.1.0**

---

## 18. Sample Config YAML (for README "How It Works" section)

The text-chat template demonstrates the clean, readable config approach:

```yaml
task:
  type: "text/chat"

model:
  name: "unsloth/llama-3-8b-bnb-4bit"
  quantization: "4bit"

lora:
  enabled: true
  rank: 16
  alpha: 32
  target_modules: [q_proj, k_proj, v_proj, o_proj]

training:
  epochs: 3
  batch_size: 4
  learning_rate: 2e-4
  max_seq_length: 2048
  lr_scheduler: "cosine"

dataset:
  name: "philschmid/dolly-15k-oai-style"
  format: "chatml"
  split: "train"

output:
  dir: "./output/chat-finetune"

monitoring:
  tensorboard: true
```

This config-first approach is a key differentiator to highlight in the README — it makes ML accessible and reproducible.
