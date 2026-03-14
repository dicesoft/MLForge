# ForgeML - Technical Documentation

Complete technical documentation for ForgeML, a universal CLI toolkit for ML model training and LLM fine-tuning.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Project Structure](#project-structure)
3. [CLI Reference](#cli-reference)
4. [Configuration System](#configuration-system)
5. [Training Backends](#training-backends)
6. [Data Pipeline](#data-pipeline)
7. [LLaMA.cpp Integration](#llamacpp-integration)
8. [Serving and Chat (llama.cpp / Ollama)](#serving-and-chat-llamacpp--ollama)
9. [Hardware Detection](#hardware-detection)
10. [Evaluation System](#evaluation-system)
11. [Publishing](#publishing)
12. [Export](#export)
13. [Serving Backends](#serving-backends)
14. [Plugin System](#plugin-system)
15. [Pipeline Runner](#pipeline-runner)
16. [Hyperparameter Search (Optuna)](#hyperparameter-search-optuna)
17. [Rich Training TUI](#rich-training-tui)
18. [Development Guide](#development-guide)
19. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

ForgeML follows a layered architecture that separates CLI concerns from business logic:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           CLI Layer (Typer)                              │
│  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐       │
│  │ init │ │train │ │ data │ │ eval │ │ pub  │ │ conv │ │ serve│ ...    │
│  └──────┘ └──────┘ └──────┘ └──────┘ └──────┘ └──────┘ └──────┘       │
└──────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                      Config System (Pydantic v2)                         │
│                YAML Loading → Validation → Defaults                      │
└──────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                        Backend Abstraction                               │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐    │
│  │   Unsloth    │ │     TRL      │ │   TRL-RL     │ │  Sentence-   │    │
│  │ (GPU-opt txt)│ │  (SFT/DPO)   │ │(PPO/KTO/ORPO)│ │ Transformers │    │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘    │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐    │
│  │  Torchtune   │ │   Axolotl    │ │   Vision     │ │  Ultralytics │    │
│  │ (Recipe-     │ │ (DeepSpeed/  │ │Classification│ │ (Obj Detect) │    │
│  │  based)      │ │  FSDP)       │ │ (HF Trainer) │ │  (YOLOv8)    │    │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘    │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐    │
│  │  Diffusers   │ │   Whisper    │ │ Audio Class  │ │    LLaVA     │    │
│  │ (Img Gen)    │ │   (ASR)      │ │ (HF Trainer) │ │  (VLM)       │    │
│  │ (SDXL LoRA)  │ │              │ │              │ │              │    │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘    │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐    │
│  │   sklearn    │ │  XGBoost/    │ │   Prophet    │ │  [Plugins]   │    │
│  │ (ML models)  │ │  LightGBM/   │ │ (TimeSeries) │ │ (Entry-point │    │
│  │              │ │  CatBoost    │ │              │ │  backends)   │    │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘    │
└──────────────────────────────────────────────────────────────────────────┘
                                  │
     ┌──────────┬─────────┬───────┼───────┬───────────┬───────────┐
     ▼          ▼         ▼       ▼       ▼           ▼           ▼
┌──────────┐┌──────────┐┌──────────┐┌──────────┐┌──────────┐┌──────────┐┌──────────┐
│ Training ││Conversion││ Serving  ││Evaluation││Publishing││  Search  ││ Pipeline │
│ SFT/QLoRA││ HF→GGUF  ││llama.cpp/││ lm-eval/ ││ HF Hub / ││ Optuna   ││ DAG/Run  │
│ DPO/PPO  ││ Quantize ││ Ollama / ││WER/ML/VLM││ModelCard ││ HPO      ││ Resume   │
│ ML/Audio ││ONNX/CoreM││ vLLM /   ││          ││          ││          ││          │
│          ││L/TFLite  ││ Gradio   ││          ││          ││          ││          │
└──────────┘└──────────┘└──────────┘└──────────┘└──────────┘└──────────┘└──────────┘
```

### Backend Hierarchy

```mermaid
classDiagram
    class BaseBackend {
        <<abstract>>
        +name: str
        +extra_name: ClassVar~str~
        +priority: ClassVar~int~
        +supported_tasks: list
        +check_requirements() bool
        +train(config, dataset, callbacks) TrainResult
        +estimate_resources(config) dict
    }

    class LLMBackend {
        <<abstract>>
        +merge_lora(model_path) Path
        +get_tokenizer() AutoTokenizer
    }

    class VisionBackend {
        <<abstract>>
    }

    class AudioBackend {
        <<abstract>>
    }

    class MultimodalBackend {
        <<abstract>>
    }

    class TabularBackend {
        <<abstract>>
    }

    BaseBackend <|-- LLMBackend
    BaseBackend <|-- VisionBackend
    BaseBackend <|-- AudioBackend
    BaseBackend <|-- MultimodalBackend
    BaseBackend <|-- TabularBackend

    LLMBackend <|-- UnslothBackend
    LLMBackend <|-- TRLBackend
    LLMBackend <|-- TRLPPOBackend
    LLMBackend <|-- TRLKTOBackend
    LLMBackend <|-- TRLORPOBackend
    LLMBackend <|-- TorchtuneBackend
    LLMBackend <|-- AxolotlBackend
    BaseBackend <|-- SentenceTransformersBackend

    VisionBackend <|-- VisionClassificationBackend
    VisionBackend <|-- UltralyticsBackend
    VisionBackend <|-- DiffusersBackend

    AudioBackend <|-- WhisperBackend
    AudioBackend <|-- AudioClassificationBackend

    MultimodalBackend <|-- LLaVABackend

    TabularBackend <|-- SklearnBackend
    TabularBackend <|-- XGBoostBackend
    TabularBackend <|-- LightGBMBackend
    TabularBackend <|-- CatBoostBackend
    TabularBackend <|-- ProphetBackend
```

### Data Flow

```mermaid
flowchart LR
    subgraph Input
        A[YAML Config]
        B[Dataset]
    end

    subgraph Processing
        C[Config Validation<br/>Pydantic v2]
        D[Task Registry<br/>Lookup]
        E[Backend Selection<br/>Auto/Manual]
        F[Data Loading<br/>Text/Vision/Audio/Tabular]
    end

    subgraph Training
        G[Backend.train]
        H[Rich TUI<br/>Progress + Metrics]
        I[Optuna HPO<br/>Optional]
    end

    subgraph Output
        J[TrainResult]
        K[Saved Model]
        L[Convert GGUF/ONNX/<br/>CoreML/TFLite]
        M[Publish HF Hub]
        N[Serve/Chat<br/>llama.cpp/Ollama/<br/>vLLM/Gradio]
    end

    A --> C --> D --> E
    B --> F
    E --> G
    F --> G
    G --> H
    I -.->|wraps| G
    G --> J --> K
    K --> L
    K --> M
    K --> N
```

### Key Design Principles

1. **Thin CLI Layer**: CLI commands parse arguments and delegate to library modules; per-modality submodules keep each file focused
2. **Config-Driven**: All training runs are reproducible via YAML config files; `backend_config` passthrough for backend-specific options
3. **Backend Abstraction**: Support multiple training backends with unified interface; `ClassVar` attributes (`extra_name`, `priority`) for self-describing registration
4. **Lazy Loading**: Heavy imports (torch, transformers) are deferred until needed
5. **Type Safety**: Full type hints and Pydantic validation throughout
6. **Plugin Architecture**: Third-party backends via `importlib.metadata` entry points with explicit activation
7. **Priority-Based Auto-Selection**: Backends declare priority; auto-selection picks highest-priority available backend per modality

---

## Project Structure

```
ForgeML/
├── src/forgeml/
│   ├── __init__.py              # Package version
│   ├── __main__.py              # Entry point: python -m forgeml
│   ├── constants.py             # FORGEML_HOME, exit codes, defaults
│   ├── exceptions.py            # Exception hierarchy with exit codes
│   ├── plugins.py               # Plugin discovery, validation, activation, scaffold
│   │
│   ├── cli/                     # Typer CLI commands (modular per-task split)
│   │   ├── app.py               # Root Typer app factory
│   │   ├── callbacks.py         # Global option callbacks (verbose, no-color)
│   │   ├── console.py           # Rich console utilities
│   │   ├── _helpers.py          # Shared CLI helper functions
│   │   ├── _train_utils.py      # Shared training utilities
│   │   ├── _predict_utils.py    # Shared predict utilities
│   │   ├── train.py             # forge train (thin dispatcher)
│   │   ├── train_llm.py         # forge train llm
│   │   ├── train_vision.py      # forge train vision
│   │   ├── train_audio.py       # forge train audio
│   │   ├── train_multimodal.py  # forge train multimodal
│   │   ├── train_ml.py          # forge train ml
│   │   ├── predict.py           # forge predict (thin dispatcher)
│   │   ├── predict_llm.py       # forge predict llm
│   │   ├── predict_vision.py    # forge predict vision
│   │   ├── predict_audio.py     # forge predict audio
│   │   ├── predict_multimodal.py # forge predict multimodal
│   │   ├── predict_ml.py        # forge predict ml
│   │   ├── convert.py           # forge convert gguf/quantize/onnx/coreml/tflite
│   │   ├── serve.py             # forge serve llamacpp/ollama/vllm/gradio
│   │   ├── chat.py              # forge chat
│   │   ├── hardware.py          # forge hardware
│   │   ├── init_cmd.py          # forge init (externalized templates)
│   │   ├── data.py              # forge data prepare/augment/version/validate
│   │   ├── eval.py              # forge eval llm/audio/ml/gguf-perplexity/gguf-compare
│   │   ├── run.py               # forge run (pipeline runner)
│   │   ├── publish.py           # forge publish hf/modelcard
│   │   ├── plugin.py            # forge plugin list/info/activate/deactivate/install/init
│   │   └── tensorboard.py       # forge tensorboard
│   │
│   ├── config/                  # Configuration system
│   │   ├── models.py            # Pydantic v2 config models (ForgeConfig + backend_config, etc.)
│   │   ├── loader.py            # YAML loading and validation
│   │   ├── defaults.py          # Default values per task
│   │   └── pipeline.py          # PipelineConfig / PipelineStep models
│   │
│   ├── tasks/                   # Task type system + registry
│   │   ├── types.py             # Task type definitions
│   │   ├── registry.py          # Task registration and lookup
│   │   ├── text.py              # Text tasks (chat, instruction, dpo, rlhf, kto, orpo,
│   │   │                        #   code, embedding, ner, summarization, translation, qa)
│   │   ├── vision.py            # Vision task types
│   │   ├── audio.py             # Audio task types (audio/asr, audio/classification)
│   │   ├── multimodal.py        # Multimodal task types (multimodal/vlm)
│   │   └── tabular.py           # Tabular task types (tabular/classification, regression, timeseries)
│   │
│   ├── backends/                # Training backends (auto-discovered via pkgutil + plugins)
│   │   ├── base.py              # ABC: BaseBackend (ClassVar: extra_name, priority),
│   │   │                        #   LLMBackend, VisionBackend, AudioBackend,
│   │   │                        #   MultimodalBackend, TabularBackend
│   │   ├── registry.py          # Dynamic priority-based auto-selection + plugin loading
│   │   ├── result.py            # TrainResult dataclass
│   │   ├── callbacks.py         # Training callback interface
│   │   ├── rich_callback.py     # Rich TUI progress + summary callbacks
│   │   ├── progress.py          # ForgeProgressDisplay for non-HF backends
│   │   ├── unsloth.py           # Unsloth backend (GPU-optimized text, priority=50)
│   │   ├── trl.py               # TRL backend (SFT/DPO, priority=60)
│   │   ├── trl_rl.py            # TRL-RL backend (PPO/KTO/ORPO)
│   │   ├── torchtune_backend.py # Torchtune backend (recipe-based, priority=70)
│   │   ├── axolotl.py           # Axolotl backend (DeepSpeed/FSDP, priority=80)
│   │   ├── sentence_transformers.py  # Sentence-Transformers backend (embeddings)
│   │   ├── vision_classification.py  # Vision classification backend (HF Trainer)
│   │   ├── ultralytics.py       # Ultralytics backend (YOLOv8 detection)
│   │   ├── diffusers.py         # Diffusers backend (SDXL LoRA generation)
│   │   ├── whisper.py           # Whisper backend (ASR fine-tuning)
│   │   ├── audio_classification.py  # Audio classification backend
│   │   ├── llava.py             # LLaVA backend (VLM fine-tuning)
│   │   ├── sklearn_backend.py   # sklearn backend (RF, GB, SVM, LR, KNN)
│   │   ├── xgboost_backend.py   # XGBoost backend (GPU support)
│   │   ├── lightgbm_backend.py  # LightGBM backend
│   │   ├── catboost_backend.py  # CatBoost backend
│   │   └── prophet_backend.py   # Prophet backend (time series)
│   │
│   ├── data/                    # Data loading and processing
│   │   ├── formats.py           # DataFormat enum and column mappings
│   │   ├── loader.py            # Dataset loading (HF, local)
│   │   ├── processors.py        # Dataset processing/formatting
│   │   ├── validation.py        # Dataset validation
│   │   ├── vision_loader.py     # Vision data loading (ImageFolder, COCO, YOLO, HF)
│   │   ├── audio_loader.py      # Audio data loading (CommonVoice, LibriSpeech, etc.)
│   │   ├── multimodal_loader.py # Multimodal data loading (VLM datasets)
│   │   ├── tabular_loader.py    # Tabular data loading (CSV/Parquet)
│   │   ├── augmentation.py      # Data augmentation (image/audio/text)
│   │   ├── size_utils.py        # Dataset size estimation with HfApi fallback
│   │   ├── versioning.py        # DVC data versioning wrapper
│   │   └── cleanlab_validation.py  # Cleanlab data quality validation
│   │
│   ├── evaluation/              # Model evaluation
│   │   ├── base.py              # BaseEvaluator ABC
│   │   ├── lm_eval.py           # lm-eval-harness wrapper
│   │   ├── perplexity.py        # GGUF perplexity / llama-bench evaluation
│   │   ├── audio_eval.py        # Audio evaluation (WER, CER for ASR; accuracy for classification)
│   │   ├── ml_eval.py           # Classical ML evaluation (accuracy, F1, AUC, RMSE, MAE, R²)
│   │   ├── vlm_eval.py          # VLM evaluation (VLMEvalKit integration)
│   │   └── results.py           # EvalResult dataclass
│   │
│   ├── publishing/              # Model publishing
│   │   ├── hub.py               # HuggingFace Hub upload with chunked resume
│   │   └── model_card.py        # Per-modality model card generation with auto HW detection
│   │
│   ├── export/                  # Model export
│   │   ├── base.py              # BaseExporter ABC
│   │   ├── onnx.py              # ONNX export (text + vision)
│   │   ├── ml_onnx_export.py    # ONNX export for classical ML (skl2onnx, onnxmltools)
│   │   ├── coreml.py            # CoreML export (macOS, float16/float32)
│   │   └── tflite.py            # TFLite export (PyTorch→ONNX→TFLite, quantize+delegate)
│   │
│   ├── serving/                 # Model serving backends
│   │   ├── base.py              # BaseServingBackend ABC
│   │   ├── vllm_server.py       # vLLM high-throughput LLM serving (Linux)
│   │   └── gradio_demo.py       # Per-task Gradio web demos (7 interfaces)
│   │
│   ├── search/                  # Hyperparameter search
│   │   └── optuna_runner.py     # Optuna HPO runner with HF Trainer callback
│   │
│   ├── pipeline/                # Multi-step pipeline runner
│   │   ├── engine.py            # DAG engine (Kahn's algorithm topological sort)
│   │   ├── expressions.py       # Safe expression evaluator (AST-based, no eval/exec)
│   │   ├── executor.py          # Step executor (subprocess, no shell=True)
│   │   └── state.py             # Pipeline state tracking (JSON, resume/re-run)
│   │
│   ├── llamacpp/                # llama.cpp integration
│   │   ├── types.py             # QuantType enum, result types
│   │   ├── manager.py           # Binary management
│   │   ├── converter.py         # HF → GGUF conversion
│   │   ├── server.py            # llama.cpp server wrapper
│   │   ├── chat.py              # Chat session and REPL
│   │   └── ollama.py            # Ollama integration
│   │
│   ├── hardware/                # Hardware detection
│   │   ├── types.py             # HardwareInfo dataclasses
│   │   ├── detection.py         # GPU/CPU/RAM detection
│   │   └── matrix.py            # Recommendation matrix
│   │
│   ├── monitoring/              # Training monitoring
│   │   ├── callbacks.py         # TensorBoard callback
│   │   └── hardware.py          # Live HW utilization sparklines
│   │
│   ├── venv/                    # Virtual environment management
│   │   └── manager.py           # Venv creation, uv-first setup, editable install
│   │
│   └── utils/                   # Utilities
│       ├── imports.py           # Lazy import utilities
│       ├── paths.py             # Path helpers
│       ├── platform.py          # Platform detection
│       └── subprocess.py        # Safe subprocess execution
│
├── configs/templates/           # Template configurations (25 templates)
│   ├── text-chat.yaml
│   ├── text-instruction.yaml
│   ├── text-completion.yaml
│   ├── text-dpo.yaml
│   ├── text-rlhf.yaml
│   ├── text-kto.yaml
│   ├── text-orpo.yaml
│   ├── text-code.yaml
│   ├── text-embedding.yaml
│   ├── text-ner.yaml            # NER / token classification template
│   ├── text-summarization.yaml  # Text summarization template
│   ├── text-translation.yaml    # Machine translation template
│   ├── text-qa.yaml             # Question answering template
│   ├── vision-classification.yaml
│   ├── vision-object-detection.yaml
│   ├── vision-generation.yaml
│   ├── audio-asr.yaml           # Whisper ASR template
│   ├── audio-classification.yaml # Audio classification template
│   ├── multimodal-vlm.yaml      # LLaVA VLM template
│   ├── tabular-classification.yaml  # Tabular classification template
│   ├── tabular-regression.yaml  # Tabular regression template
│   └── tabular-timeseries.yaml  # Prophet time series template
│
├── configs/samples/             # Sample training configurations
│   ├── tinyllama-alpaca.yaml
│   ├── vit-imagenet.yaml
│   ├── qwen-coder-code.yaml
│   ├── bge-embedding.yaml
│   ├── yolov8-detection.yaml
│   ├── sdxl-lora.yaml
│   ├── whisper-arabic.yaml      # Whisper ASR sample
│   ├── llava-vlm.yaml           # LLaVA VLM sample
│   ├── xgboost-classification.yaml  # XGBoost sample
│   └── prophet-timeseries.yaml  # Prophet time series sample
│
├── configs/pipelines/           # Multi-step pipeline configurations
│   └── full-llm-pipeline.yaml   # Complete LLM workflow pipeline
│
├── tests/                       # Test suite (1388+ tests)
│   ├── unit/
│   │   ├── test_config.py       # Config validation tests
│   │   ├── test_tasks.py        # Task registry tests
│   │   ├── test_backends.py     # Backend registry and selection tests
│   │   ├── test_backends_phase2.py  # Phase 2 backend tests
│   │   ├── test_backends_vision.py  # Vision backend tests
│   │   ├── test_cli.py          # CLI command tests
│   │   ├── test_data.py         # Text data pipeline tests
│   │   ├── test_edge_cases.py   # Edge case and error handling tests
│   │   ├── test_evaluation.py   # Evaluation framework tests
│   │   ├── test_hardware.py     # Hardware detection tests
│   │   ├── test_llamacpp.py     # LLaMA.cpp tests
│   │   ├── test_onnx_export.py  # ONNX export tests
│   │   ├── test_publishing.py   # HuggingFace Hub publishing tests
│   │   ├── test_serving.py      # Serving tests
│   │   ├── test_tensorboard.py  # TensorBoard callback tests
│   │   ├── test_utils.py        # Utility tests
│   │   ├── test_venv.py         # Venv management tests
│   │   ├── test_venv_extras.py  # Venv extras installation tests
│   │   ├── test_vision_data.py  # Vision data loader tests
│   │   ├── test_audio.py        # Audio backend/loader tests (Phase 3a)
│   │   ├── test_multimodal.py   # Multimodal backend/loader tests (Phase 3a)
│   │   ├── test_augmentation.py # Data augmentation tests (Phase 3a)
│   │   ├── test_regression_phase3a.py  # Phase 3a regression tests
│   │   ├── test_tabular.py      # Tabular backend/loader tests (Phase 3b)
│   │   ├── test_ml_export.py    # ML ONNX export tests (Phase 3b)
│   │   ├── test_regression_phase3b.py  # Phase 3b regression tests
│   │   ├── test_phase3c.py      # Phase 3c feature tests (Optuna, pipeline, DVC, Cleanlab)
│   │   ├── test_pipeline_integration.py  # Pipeline runner integration tests
│   │   ├── test_expression_security.py   # Expression evaluator security tests
│   │   ├── test_registry.py     # Backend registry + ClassVar tests (Phase 4)
│   │   ├── test_new_text_tasks.py  # NER/summarization/translation/QA task tests
│   │   ├── test_torchtune_backend.py  # Torchtune backend tests
│   │   ├── test_axolotl_backend.py  # Axolotl backend tests
│   │   ├── test_coreml_export.py    # CoreML export tests
│   │   ├── test_tflite_export.py    # TFLite export tests
│   │   ├── test_vllm_serve.py       # vLLM serving tests
│   │   ├── test_gradio_serve.py     # Gradio demo tests
│   │   ├── test_plugin_system.py    # Plugin system tests
│   │   └── test_model_card_enhanced.py  # Enhanced model card tests
│   ├── integration/
│   └── fixtures/
│
├── docs/                        # MkDocs documentation (26 pages)
│   ├── Documentation.md         # This file
│   ├── index.md                 # MkDocs landing page
│   ├── getting-started.md       # Quick start guide
│   ├── cli-reference.md         # Full CLI reference
│   ├── evaluation-guide.md      # Evaluation guide
│   ├── optuna-guide.md          # Optuna HPO guide
│   ├── publishing.md            # HF Hub publishing guide
│   ├── pipelines.md             # Pipeline runner guide
│   ├── plugins.md               # Plugin development guide
│   └── plans/                   # Implementation plans
│
├── .github/workflows/           # CI/CD
│   ├── ci.yml                   # Testing workflow
│   └── lint.yml                 # Linting workflow
│
├── mkdocs.yml                   # MkDocs Material theme config
├── pyproject.toml               # Package configuration
└── README.md                    # User-facing documentation
```

---

## CLI Reference

### Global Options

All commands support these global options:

```bash
forge [OPTIONS] COMMAND [ARGS]...

Options:
  -V, --version      Show version and exit
  -v, --verbose      Increase verbosity (-v, -vv)
  --quiet            Suppress all output except errors
  --no-color         Disable color output (respects NO_COLOR env var)
```

### Command Reference

#### `forge init`

Scaffold a new ForgeML project with a config template.

```bash
forge init PROJECT_NAME [--template TEMPLATE] [--no-interactive]

Arguments:
  PROJECT_NAME         Name of the project directory to create

Options:
  -t, --template      Config template: text/chat, text/instruction, text/dpo
  --no-interactive    Skip interactive prompts

Exit Codes:
  0   Success
  1   Directory already exists
  2   Invalid template
```

**Templates:**

| Template | Task Type | Format | Default Model |
|----------|-----------|--------|---------------|
| text/chat | text/chat | ChatML | unsloth/Llama-3.2-3B |
| text/instruction | text/instruction | Alpaca | unsloth/Llama-3.2-3B |
| text/dpo | text/dpo | DPO pairs | unsloth/Llama-3.2-3B |
| text/rlhf | text/rlhf | PPO | unsloth/Llama-3.2-3B |
| text/kto | text/kto | Binary preference | unsloth/Llama-3.2-3B |
| text/orpo | text/orpo | DPO pairs | unsloth/Llama-3.2-3B |
| text/code | text/code | Instruction | unsloth/Qwen2.5-Coder-3B |
| text/embedding | text/embedding | Pairs | BAAI/bge-small-en-v1.5 |
| text/ner | text/ner | Token tags | dslim/bert-base-NER |
| text/summarization | text/summarization | Article-summary | facebook/bart-large-cnn |
| text/translation | text/translation | Source-target | Helsinki-NLP/opus-mt-en-de |
| text/qa | text/qa | Context-Q-A | deepset/roberta-base-squad2 |
| vision/classification | vision/classification | ImageFolder | google/vit-base-patch16-224 |
| vision/object_detection | vision/object_detection | YOLO | yolov8n |
| vision/generation | vision/generation | Image pairs | stabilityai/sdxl |
| audio/asr | audio/asr | CommonVoice | openai/whisper-small |
| audio/classification | audio/classification | Audio files | facebook/wav2vec2-base |
| multimodal/vlm | multimodal/vlm | Image-text | llava-hf/llava-1.5-7b-hf |
| tabular/classification | tabular/classification | CSV | sklearn (random_forest) |
| tabular/regression | tabular/regression | CSV | sklearn (random_forest) |
| tabular/timeseries | tabular/timeseries | CSV | prophet |

**Generated Structure:**

```
PROJECT_NAME/
├── forge.yaml           # Config file
├── data/                # Training data directory
└── .gitignore          # Git ignore patterns
```

---

#### `forge train llm`

Train an LLM using the specified configuration.

```bash
forge train llm [--config PATH] [--yes]

Options:
  -c, --config PATH   Path to config YAML (default: forge.yaml)
  -y, --yes           Skip confirmation prompt

Exit Codes:
  0   Success
  1   General error
  2   Config error
  3   Backend error
  10  Interrupted (Ctrl+C)
```

**Training Flow:**

1. Load and validate YAML config
2. Show pre-training summary table
3. Estimate VRAM requirements
4. Prompt for confirmation (unless --yes)
5. Load and validate dataset
6. Set up monitoring callbacks (TensorBoard)
7. Run training with selected backend
8. Display training metrics
9. Show next steps (convert, quantize, serve)

**Keyboard Interrupt:**

Pressing Ctrl+C during training gracefully stops and saves the current checkpoint. Resume by re-running the same command.

---

#### `forge train vision`

Train a vision model using the specified configuration.

```bash
forge train vision [--config PATH] [--yes] [--quiet]

Options:
  -c, --config PATH   Path to config YAML (default: forge.yaml)
  -y, --yes           Skip confirmation prompt
  -q, --quiet         Suppress progress display

Exit Codes:
  0   Success
  1   General error
  2   Config error
  3   Backend error
  10  Interrupted (Ctrl+C)
```

**Supported Task Types:**

| Task | Backend | Description |
|------|---------|-------------|
| vision/classification | vision-classification | Image classification with HF Trainer |
| vision/object_detection | ultralytics | YOLOv8 object detection |
| vision/generation | diffusers | SDXL LoRA image generation |

**Training Flow:**

1. Load and validate YAML config
2. Show pre-training summary (model, dataset, task)
3. Load and validate vision dataset (ImageFolder, HF Hub, COCO, YOLO)
4. Report source image dimensions
5. Prompt for confirmation (unless --yes)
6. Run training with auto-selected vision backend
7. Display Rich training TUI with progress, metrics, sparkline
8. Show training summary panel

---

#### `forge train audio`

Train an audio model (ASR or classification).

```bash
forge train audio [--config PATH] [--yes]

Options:
  -c, --config PATH   Path to config YAML (default: forge.yaml)
  -y, --yes           Skip confirmation prompt

Exit Codes:
  0   Success
  2   Config error
  3   Backend error
  10  Audio error
```

**Supported Task Types:**

| Task | Backend | Description |
|------|---------|-------------|
| audio/asr | whisper | Speech recognition (Whisper fine-tuning) |
| audio/classification | audio-classification | Audio event/scene classification |

---

#### `forge train multimodal`

Train a multimodal model (vision-language).

```bash
forge train multimodal [--config PATH] [--yes]

Options:
  -c, --config PATH   Path to config YAML (default: forge.yaml)
  -y, --yes           Skip confirmation prompt

Exit Codes:
  0   Success
  2   Config error
  3   Backend error
```

**Supported Task Types:**

| Task | Backend | Description |
|------|---------|-------------|
| multimodal/vlm | llava | Vision-language model fine-tuning (LLaVA) |

---

#### `forge train ml`

Train a classical ML model (tabular data).

```bash
forge train ml [--config PATH] [--yes]

Options:
  -c, --config PATH   Path to config YAML (default: forge.yaml)
  -y, --yes           Skip confirmation prompt

Exit Codes:
  0   Success
  2   Config error
  3   Backend error
```

**Supported Task Types:**

| Task | Backend | Description |
|------|---------|-------------|
| tabular/classification | sklearn, xgboost, lightgbm, catboost | Tabular classification |
| tabular/regression | sklearn, xgboost, lightgbm, catboost | Tabular regression |
| tabular/timeseries | prophet | Time series forecasting |

---

#### `forge data prepare`

Download and validate a dataset without training.

```bash
forge data prepare [--config PATH]

Options:
  -c, --config PATH   Path to config YAML (default: forge.yaml)

Exit Codes:
  0   Success
  2   Config error
  4   Network error
```

**Features:**

- Downloads HuggingFace datasets with size checking
- Validates data format and column requirements
- Reports dataset statistics (samples, columns, splits)
- Supports text, vision, audio, and tabular datasets

---

#### `forge data augment`

Apply data augmentation to a dataset.

```bash
forge data augment --config PATH [--output PATH]

Options:
  -c, --config PATH    Config with augmentation settings [required]
  -o, --output PATH    Output directory for augmented data

Exit Codes:
  0   Success
  2   Config error
  11  Data pipeline error
```

**Augmentation Types:**

| Modality | Techniques |
|----------|------------|
| Image | Random crop, flip, rotation, color jitter, Gaussian blur, perspective |
| Audio | Time stretch, pitch shift, noise injection, speed perturbation |
| Text | Synonym replacement, random insertion, random swap, back-translation |

**Requirements:** `pip install forgeml[augmentation]` (installs `nlpaug`, `audiomentations`)

---

#### `forge data version`

Version datasets using DVC.

```bash
forge data version SUBCOMMAND [OPTIONS]

Subcommands:
  init           Initialize DVC in the project
  track PATH     Track a file/directory with DVC
  push           Push tracked data to remote
  pull           Pull tracked data from remote
  status         Show DVC tracking status

Exit Codes:
  0   Success
  11  Data pipeline error
```

**Requirements:** `pip install forgeml[dvc]` (installs `dvc`)

---

#### `forge data validate`

Validate dataset quality using Cleanlab.

```bash
forge data validate --config PATH [--threshold FLOAT]

Options:
  -c, --config PATH       Config with dataset settings [required]
  --threshold FLOAT       Confidence threshold for issue detection (default: 0.5)

Exit Codes:
  0   Success
  11  Data pipeline error
```

**Features:**

- Detects label errors and noisy labels
- Identifies near-duplicate and outlier samples
- Provides confidence scores for each issue
- Reports summary statistics

**Requirements:** `pip install forgeml[cleanlab]`

---

#### `forge run`

Execute a multi-step pipeline from a YAML definition.

```bash
forge run PIPELINE_YAML [--dry-run] [--resume] [--step NAME]

Arguments:
  PIPELINE_YAML         Path to pipeline YAML file [required]

Options:
  --dry-run             Show execution plan without running
  --resume              Resume from last checkpoint
  --step NAME           Run only a specific step

Exit Codes:
  0   Success
  13  Pipeline error
```

**Pipeline YAML Format:**

```yaml
name: my-pipeline
variables:
  config_path: configs/samples/tinyllama-alpaca.yaml
  output_dir: ./output
steps:
  - name: prepare_data
    command: forge
    args: [data, prepare, --config, "${config_path}"]
  - name: train
    command: forge
    args: [train, llm, --config, "${config_path}"]
    depends_on: [prepare_data]
    timeout: 7200
  - name: evaluate
    command: forge
    args: [eval, llm, --model, "${output_dir}"]
    depends_on: [train]
    when: "steps.train.exit_code == 0"
```

**Features:**

- DAG-based dependency resolution (Kahn's algorithm)
- Variable substitution with `${var}` syntax
- Conditional execution with `when` expressions
- Step timeouts
- Resume from checkpoint (JSON state file)
- Dry-run mode for pipeline validation

---

#### `forge eval llm`

Evaluate a language model using lm-eval-harness benchmarks.

```bash
forge eval llm --model PATH [--tasks TASKS] [--batch-size N] [--num-fewshot N]

Options:
  -m, --model PATH      Model directory [required]
  --tasks TEXT           Comma-separated benchmark tasks (default: common suite)
  --batch-size INT      Evaluation batch size (default: auto)
  --num-fewshot INT     Number of few-shot examples (default: 0)

Exit Codes:
  0   Success
  7   Evaluation error
```

**Common Benchmark Tasks:**

arc_challenge, arc_easy, hellaswag, mmlu, truthfulqa_mc2, winogrande, gsm8k, boolq, piqa, openbookqa

---

#### `forge eval gguf-perplexity`

Measure perplexity of a GGUF model using llama.cpp.

```bash
forge eval gguf-perplexity --model PATH [--ctx-size N]

Options:
  -m, --model PATH      GGUF model file [required]
  --ctx-size INT        Context window size (default: 512)

Exit Codes:
  0   Success
  6   LLaMA.cpp error
  7   Evaluation error
```

---

#### `forge eval gguf-compare`

Compare multiple GGUF models side by side using llama-bench.

```bash
forge eval gguf-compare --models PATH [PATH...]

Options:
  -m, --models PATH...  GGUF model files to compare [required, multiple]

Exit Codes:
  0   Success
  6   LLaMA.cpp error
  7   Evaluation error
```

---

#### `forge eval audio`

Evaluate an audio model (WER for ASR, accuracy for classification).

```bash
forge eval audio --model PATH --dataset PATH [--task TASK]

Options:
  -m, --model PATH      Model directory [required]
  -d, --dataset PATH    Evaluation dataset [required]
  --task TEXT            Task type: audio/asr or audio/classification

Exit Codes:
  0   Success
  7   Evaluation error
  10  Audio error
```

**Metrics by Task:**

| Task | Metrics |
|------|---------|
| audio/asr | WER (Word Error Rate), CER (Character Error Rate) |
| audio/classification | Accuracy, F1 Score, Confusion Matrix |

---

#### `forge eval ml`

Evaluate a classical ML model.

```bash
forge eval ml --model PATH --dataset PATH [--task TASK]

Options:
  -m, --model PATH      Model file (pickle/joblib) [required]
  -d, --dataset PATH    Evaluation dataset (CSV/Parquet) [required]
  --task TEXT            Task type: tabular/classification or tabular/regression

Exit Codes:
  0   Success
  7   Evaluation error
```

**Metrics by Task:**

| Task | Metrics |
|------|---------|
| tabular/classification | Accuracy, F1 (macro/micro/weighted), AUC-ROC, Confusion Matrix |
| tabular/regression | RMSE, MAE, R² Score, Explained Variance |

---

#### `forge publish hf`

Publish a model to the HuggingFace Hub.

```bash
forge publish hf --model PATH [--repo-id ID] [--private]

Options:
  -m, --model PATH      Model directory [required]
  --repo-id TEXT        Repository ID (default: auto from folder name)
  --private             Create a private repository

Exit Codes:
  0   Success
  8   Publishing error
```

**Authentication:**

Requires a HuggingFace token with write access. Set via:
- `HF_TOKEN` environment variable, or
- `huggingface-cli login`

**Features:**

- Chunked upload with resume support
- Auto-generates model card (README.md) with training details
- Creates repository if it does not exist

---

#### `forge convert gguf`

Convert a Hugging Face model to GGUF format.

```bash
forge convert gguf --model PATH [--output PATH] [--type TYPE] [--install-llamacpp]

Options:
  -m, --model PATH       Model directory [required]
  -o, --output PATH      Output GGUF path (default: {model}.gguf)
  -t, --type TYPE        Output type: f16 (default), bf16, f32, q8_0
  --install-llamacpp     Auto-download llama.cpp if not installed

Exit Codes:
  6   LLaMA.cpp error (binaries not found, conversion failed)
```

**Output Types:**

| Type | Description | Size |
|------|-------------|------|
| f16 | 16-bit float | 50% of FP32 |
| bf16 | Brain float 16 | 50% of FP32 |
| f32 | 32-bit float | 100% |
| q8_0 | 8-bit quantization | 25% of FP32 |

---

#### `forge convert quantize`

Quantize a GGUF file to a smaller type.

```bash
forge convert quantize --input PATH --quant TYPE [--output PATH] [--install-llamacpp]

Options:
  -i, --input PATH     Input GGUF file [required]
  -q, --quant TYPE     Quantization type [required]
  -o, --output PATH    Output path (default: auto-generated)
  --install-llamacpp   Auto-download llama.cpp if not installed

Exit Codes:
  6   LLaMA.cpp error
```

**Quantization Types:**

| Type | Description | Relative Size |
|------|-------------|---------------|
| q4_0 | 4-bit round-to-nearest | 12.5% |
| q4_1 | 4-bit with delta | 14.0% |
| q4_k_s | 4-bit k-quants small | 14.0% |
| q4_k_m | 4-bit k-quants medium | 14.8% |
| q5_0 | 5-bit round-to-nearest | 15.6% |
| q5_1 | 5-bit with delta | 17.2% |
| q5_k_s | 5-bit k-quants small | 17.2% |
| q5_k_m | 5-bit k-quants medium | 18.0% |
| q6_k | 6-bit k-quants | 20.3% |
| q8_0 | 8-bit round-to-nearest | 25.0% |
| q8_k | 8-bit k-quants | 25.0% |
| f16 | 16-bit float | 50.0% |
| bf16 | Brain float 16 | 50.0% |
| f32 | 32-bit float | 100.0% |

---

#### `forge convert onnx`

Export a HuggingFace model to ONNX format.

```bash
forge convert onnx --model PATH [--output PATH] [--opset INT] [--quantize]

Options:
  -m, --model PATH      Model directory [required]
  -o, --output PATH     Output directory (default: {model}-onnx)
  --opset INT           ONNX opset version (default: 17)
  --quantize            Apply dynamic quantization after export

Exit Codes:
  0   Success
  9   Export error
```

**Supported Model Types:**

- Text models (causal LM)
- Vision models (classification, detection, generation)

**Requirements:**

Requires the `optimum` library: `pip install forgeml[onnx]`

---

#### `forge predict vision`

Run inference on images using a trained vision model.

```bash
forge predict vision INPUT --model PATH [--top-k N] [--format FORMAT]

Arguments:
  INPUT                  Image file or directory of images

Options:
  -m, --model PATH      Model directory [required]
  --top-k INT           Number of top predictions to show (default: 5)
  --format TEXT          Output format: table (default), json

Exit Codes:
  0   Success
  1   General error
```

**Features:**

- Accepts single image file or directory (recursive)
- Supports JPG, PNG, BMP, GIF, WebP, TIFF formats
- Displays top-k predictions with confidence scores
- JSON output mode for scripting

---

#### `forge predict llm`

Run LLM text generation inference.

```bash
forge predict llm --prompt TEXT --model PATH [--max-tokens N] [--output PATH]

Options:
  -p, --prompt TEXT     Prompt text [required]
  -m, --model PATH      Model directory [required]
  --max-tokens INT      Maximum tokens to generate (default: 256)
  -o, --output PATH     Save results to file (.json, .jsonl, .csv, .txt)
```

---

#### `forge predict ml`

Run classical ML inference on tabular data.

```bash
forge predict ml INPUT --model PATH [--output PATH]

Arguments:
  INPUT                  CSV or Parquet file with input data

Options:
  -m, --model PATH      Model directory [required]
  --periods INT         Forecast periods (Prophet only)
  -o, --output PATH     Save results to file
```

---

#### `forge predict audio`

Run audio model inference.

```bash
forge predict audio INPUT --model PATH [--output PATH]

Arguments:
  INPUT                  Audio file (.wav, .mp3, .flac, .ogg, .opus, .m4a)

Options:
  -m, --model PATH      Model directory [required]
  -o, --output PATH     Save results to file
```

Auto-detects ASR (Whisper transcription) vs classification from model config.

---

#### `forge predict multimodal`

Run VLM inference with image + text prompt.

```bash
forge predict multimodal INPUT --prompt TEXT --model PATH [--output PATH]

Arguments:
  INPUT                  Image file

Options:
  -p, --prompt TEXT     Text prompt [required]
  -m, --model PATH      Model directory [required]
  -o, --output PATH     Save results to file
```

---

#### `forge convert coreml`

Convert a HuggingFace model to Apple CoreML format.

```bash
forge convert coreml --model PATH [--output PATH] [--precision PRECISION]

Options:
  -m, --model PATH      Model directory [required]
  -o, --output PATH     Output path for .mlpackage
  --precision TEXT       float16 or float32 (default: float16)

Exit Codes:
  9   Export error (not macOS, missing coremltools)
```

**Requirements:** macOS only. `pip install forgeml[coreml]` (installs `coremltools`)

---

#### `forge convert tflite`

Convert a model to TensorFlow Lite format.

```bash
forge convert tflite --model PATH [--output PATH] [--quantize] [--delegate TEXT]

Options:
  -m, --model PATH      Model directory [required]
  -o, --output PATH     Output path for .tflite
  --quantize            Apply post-training quantization
  --delegate TEXT       TFLite delegate: gpu, nnapi, hexagon

Exit Codes:
  9   Export error
```

**Pipeline:** PyTorch → ONNX → TFLite (via tf2onnx or onnx-tf)

**Requirements:** `pip install forgeml[tflite]` (installs `tensorflow`, `tf2onnx`, `onnx`)

---

#### `forge publish modelcard`

Generate an enhanced model card for a trained model.

```bash
forge publish modelcard --model PATH [--output PATH]

Options:
  -m, --model PATH      Model directory [required]
  -o, --output PATH     Output path (default: model_dir/README.md)
```

Generates per-modality model cards with auto-detected hardware info, training metadata, and usage examples.

---

#### `forge serve llamacpp`

Start a llama.cpp inference server.

```bash
forge serve llamacpp --model PATH [--port PORT] [--ctx-size SIZE] [--gpu-layers N]

Options:
  -m, --model PATH     GGUF model file [required]
  -p, --port INT       Server port (default: 8080)
  --ctx-size INT       Context window (default: 2048)
  -ngl, --gpu-layers INT  GPU layers (-1 for all, default: -1)

Exit Codes:
  6   Server error
```

**API Endpoints:**

- `GET /health` — Health check
- `POST /v1/chat/completions` — OpenAI-compatible chat completions
- `POST /v1/completions` — Text completions

**Example curl:**

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

---

#### `forge serve ollama`

Create an Ollama model from a GGUF file.

```bash
forge serve ollama --model PATH --name NAME [--template TEMPLATE]

Options:
  -m, --model PATH      GGUF model file [required]
  -n, --name TEXT       Ollama model name [required]
  -t, --template TEXT   Chat template override

Templates:
  chatml, llama, llama3, mistral

Exit Codes:
  6   Ollama error (not installed, creation failed)
```

**Auto-Detection:**

If no template is specified, ForgeML attempts to auto-detect from the model filename:

- Contains "llama-3", "llama3" → llama3
- Contains "llama-2", "llama2" → llama
- Contains "mistral", "mixtral" → mistral
- Default → chatml

---

#### `forge serve vllm`

Serve a model via vLLM with OpenAI-compatible API.

```bash
forge serve vllm --model PATH [--port PORT] [--tensor-parallel N]

Options:
  -m, --model PATH       Model directory or HF model name [required]
  -p, --port INT         Server port (default: 8000)
  --tensor-parallel INT  Number of GPUs for tensor parallelism (default: 1)
  --max-model-len INT    Maximum model context length

Exit Codes:
  14  Serving error
```

**Features:**

- OpenAI-compatible API (`/v1/chat/completions`, `/v1/completions`)
- Continuous batching for high throughput
- Tensor parallelism for multi-GPU serving
- PagedAttention for efficient KV cache management

**Requirements:** Linux only. `pip install forgeml[vllm]`

---

#### `forge serve gradio`

Launch a Gradio web demo for a trained model.

```bash
forge serve gradio --model PATH [--port PORT] [--task TASK]

Options:
  -m, --model PATH      Model directory [required]
  -p, --port INT        Server port (default: 7860)
  --task TEXT            Task type for interface selection (auto-detected)

Exit Codes:
  14  Serving error
```

**Auto-generated interfaces by task:**

| Task Category | Interface Type |
|--------------|----------------|
| text/* | Chat/text generation interface |
| vision/classification | Image upload + classification results |
| vision/object_detection | Image upload + bounding box overlay |
| audio/asr | Audio upload + transcription output |
| audio/classification | Audio upload + classification results |
| multimodal/vlm | Image upload + text input + response |
| tabular/* | CSV upload + prediction table |

**Requirements:** `pip install forgeml[gradio]`

---

#### `forge plugin list`

List available and active backend plugins.

```bash
forge plugin list

# Shows installed plugins with activation status
```

---

#### `forge plugin activate`

Activate a third-party backend plugin.

```bash
forge plugin activate PLUGIN_NAME
```

Activates the plugin in `~/.forgeml/plugins.json`. The backend becomes available for training.

---

#### `forge plugin deactivate`

Deactivate a backend plugin.

```bash
forge plugin deactivate PLUGIN_NAME
```

---

#### `forge plugin init`

Scaffold a new plugin project.

```bash
forge plugin init PLUGIN_NAME [--output PATH]
```

Generates a plugin project with:

- `pyproject.toml` with entry point configuration
- Backend stub implementing `BaseBackend`
- Test file
- README

---

#### `forge chat`

Interactive chat with a model.

```bash
forge chat --model PATH [--system PROMPT] [--backend BACKEND]

Options:
  -m, --model PATH      GGUF file or Ollama model name [required]
  -s, --system TEXT     System prompt
  -b, --backend TEXT    llamacpp or ollama (auto-detected)

Interactive Commands:
  /exit, /quit          Exit chat
  /clear                Clear conversation history
  /system <prompt>      Change system prompt
```

**Backend Auto-Detection:**

- Model ends with `.gguf` → llamacpp
- Otherwise → ollama

**llama.cpp Chat:**

- Starts a local llama.cpp server on port 8081
- Automatically stops on exit
- Streams responses for real-time display

**Ollama Chat:**

- Connects to Ollama server at localhost:11434
- Requires Ollama to be running (`ollama serve`)

---

#### `forge hardware`

Display hardware information and recommendations.

```bash
forge hardware [--json] [--task TASK]

Options:
  --json          Output in JSON format
  --task TASK     Show recommendations: sft, dpo

Exit Codes:
  5   Hardware detection error
```

**Output:**

- CPU name and core count
- Total and available RAM
- GPU details (name, VRAM, CUDA version, compute capability)
- Task-specific recommendations (with --task)

---

#### `forge tensorboard`

Launch TensorBoard to visualize training logs.

```bash
forge tensorboard [--logdir PATH] [--port PORT]

Options:
  --logdir PATH    TensorBoard log directory (default: output/runs)
  --port INT       Server port (default: 6006)
```

---

## Configuration System

### Pydantic Models

Configuration is defined in `src/forgeml/config/models.py` using Pydantic v2.

#### TaskConfig

```python
class TaskConfig(BaseModel):
    type: str  # Format: "modality/subtask" (e.g., "text/chat")
```

**Valid Task Types:**

- `text/chat` — Conversational fine-tuning
- `text/instruction` — Instruction following
- `text/dpo` — Direct Preference Optimization
- `text/rlhf` — Reinforcement Learning from Human Feedback (PPO)
- `text/kto` — Kahneman-Tversky Optimization
- `text/orpo` — Odds Ratio Preference Optimization
- `text/code` — Code generation fine-tuning
- `text/embedding` — Embedding / retrieval training
- `text/ner` — Named entity recognition (token classification)
- `text/summarization` — Text summarization
- `text/translation` — Machine translation
- `text/qa` — Question answering (extractive)
- `vision/classification` — Image classification
- `vision/object_detection` — Object detection (YOLOv8)
- `vision/generation` — Image generation (SDXL LoRA / DreamBooth)

#### ModelConfig

```python
class ModelConfig(BaseModel):
    name: str                      # Model ID or path
    quantization: str | None     # "4bit", "8bit", or None
    dtype: str | None              # "bfloat16", "float16", or None
    trust_remote_code: bool = False
    max_seq_length: int | None
    reward_model: str | None       # Reward model for PPO/RLHF
    num_labels: int | None         # Number of labels (vision classification)
    classifier_dropout: float | None  # Classifier dropout (vision)
    vae: str | None                # VAE model override (diffusers)
    freeze_vision: bool | None     # Freeze backbone (vision classification)
```

#### LoRAConfig

```python
class LoRAConfig(BaseModel):
    enabled: bool = True
    rank: int = 16                 # LoRA rank (r)
    alpha: int = 32                # LoRA alpha
    target_modules: list[str] | None
    dropout: float = 0.0
```

**Validation:**

- rank > 0
- alpha > 0
- 0.0 <= dropout <= 1.0

#### TrainingConfig

```python
class TrainingConfig(BaseModel):
    method: str = "auto"
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    weight_decay: float = 0.01
    lr_scheduler: str = "cosine"   # "linear", "cosine", "constant"
    fp16: bool = False
    bf16: bool = False
    seed: int = 42
    beta: float | None             # Beta parameter for DPO/KTO
    max_train_steps: int | None    # Step-based training (diffusers)
    early_stopping_patience: int | None
    early_stopping_metric: str | None
    mixed_precision: str | None    # "fp16", "bf16", or None
    image_size: int | None         # Target image size (vision)
    eval_strategy: str | None      # "epoch" or "steps"
    eval_steps: int | None         # Eval every N steps
```

**Validation:**

- All numeric values must be positive
- eval_strategy must be "epoch" or "steps" if set
- eval_steps must be positive if set

#### DatasetConfig

```python
class DatasetConfig(BaseModel):
    path: str | None               # Local file path
    name: str | None               # Hugging Face dataset name
    format: str | None             # Data format
    split: str = "train"
    columns: dict[str, str] | None # Column mapping
    max_samples: int | None        # Limit number of samples
    min_per_class: int | None      # Min samples per class (streaming)
    streaming: bool = False        # Stream instead of full download
    trust_remote_code: bool = False # Allow custom dataset loading scripts
    num_classes: int | None        # Limit number of classes used
    val_split: float | str | None  # Validation split (fraction or HF split name)
    test_split: float | str | None # Test split (fraction or HF split name)
```

**Validation:**

- num_classes must be positive if set
- val_split as float must be between 0.0 and 1.0
- test_split as float must be between 0.0 and 1.0

#### ForgeConfig (Root)

```python
class ForgeConfig(BaseModel):
    task: TaskConfig
    backend: str = "auto"          # "auto", "unsloth", "trl", "torchtune", "axolotl", etc.
    backend_config: dict[str, Any] = {}  # Passthrough for backend-specific options
    model: ModelConfig
    lora: LoRAConfig = LoRAConfig()
    training: TrainingConfig = TrainingConfig()
    dataset: DatasetConfig = DatasetConfig()
    output: OutputConfig = OutputConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    llamacpp: LlamaCppConfig = LlamaCppConfig()
    ollama: OllamaConfig = OllamaConfig()
```

### Config Loader

```python
from forgeml.config.loader import load_config
from forgeml.config.models import ForgeConfig

config: ForgeConfig = load_config(Path("forge.yaml"))
```

**Features:**

- YAML parsing with `yaml.safe_load()`
- Pydantic validation with detailed error messages
- Sensible defaults for all fields
- Extra field rejection (catches typos)

---

## Training Backends

### Backend Architecture

Backends implement the `BaseBackend` interface:

```python
from abc import ABC, abstractmethod
from typing import ClassVar

class BaseBackend(ABC):
    extra_name: ClassVar[str] = ""     # pip extra name (e.g. "unsloth")
    priority: ClassVar[int] = 100      # Lower = higher priority in auto-selection

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def supported_tasks(self) -> list[str]: ...

    @abstractmethod
    def check_requirements(self) -> bool: ...

    @abstractmethod
    def train(self, config, dataset, callbacks) -> TrainResult: ...

    def estimate_resources(self, config) -> dict: ...
```

Six specialised subclasses extend `BaseBackend`:

- **LLMBackend** — adds `merge_lora()` and `get_tokenizer()` for text models
- **VisionBackend** — base for vision-specific backends
- **AudioBackend** — base for audio-specific backends
- **MultimodalBackend** — base for multimodal backends
- **TabularBackend** — base for classical ML backends

**ClassVar Convention:** Each concrete backend declares `extra_name` and `priority` as class-level attributes. The registry reads these dynamically — no hardcoded fallback maps.

### Available Backends

#### Unsloth Backend

- **Module:** `src/forgeml/backends/unsloth.py`
- **Package:** `pip install unsloth`
- **Best For:** Fast GPU training with 4-bit quantization
- **Supported Tasks:** text/chat, text/instruction, text/dpo

**Features:**

- 2x faster training than standard TRL
- 70% less VRAM usage
- Automatic gradient checkpointing
- Built-in QLoRA support

#### TRL Backend

- **Module:** `src/forgeml/backends/trl.py`
- **Package:** `pip install trl`
- **Best For:** CPU training, MPS (Apple Silicon), general compatibility
- **Supported Tasks:** text/chat, text/instruction, text/dpo

**Features:**

- CPU and MPS support
- Standard SFT and DPO trainers
- Works with any Hugging Face model

#### TRL-RL Backend (PPO / KTO / ORPO)

- **Module:** `src/forgeml/backends/trl_rl.py`
- **Package:** `pip install trl`
- **Best For:** Reinforcement learning and preference optimization methods
- **Supported Tasks:** text/rlhf (PPO), text/kto (KTO), text/orpo (ORPO)

**Sub-backends:**

| Class | Name | Task | Training Method |
|-------|------|------|-----------------|
| TRLPPOBackend | trl-ppo | text/rlhf | PPO with reward model (generate → score → optimize) |
| TRLKTOBackend | trl-kto | text/kto | Binary preference (prompt, completion, label) |
| TRLORPOBackend | trl-orpo | text/orpo | Odds ratio loss with DPO-style data |

**Features:**

- PPO requires a reward model specified in `model.reward_model`
- KTO uses binary preference data (desirable / undesirable labels)
- ORPO uses the same prompt/chosen/rejected format as DPO
- Auto device detection (CUDA, MPS, CPU)

#### Sentence-Transformers Backend

- **Module:** `src/forgeml/backends/sentence_transformers.py`
- **Package:** `pip install sentence-transformers`
- **Best For:** Embedding and retrieval model training
- **Supported Tasks:** text/embedding, text/retrieval

**Features:**

- Extends `BaseBackend` directly (not LLMBackend, since embeddings are not generative)
- Multiple loss functions: MNRL, Triplet, CoSENT, Cosine Similarity, Matryoshka
- Works with any sentence-transformers compatible model (e.g., BGE, E5, GTE)

**Supported Losses:**

| Key | Loss Class |
|-----|-----------|
| mnrl | MultipleNegativesRankingLoss |
| triplet | TripletLoss |
| cosent | CoSENTLoss |
| cosine | CosineSimilarityLoss |
| matryoshka | MatryoshkaLoss |

#### Vision Classification Backend

- **Module:** `src/forgeml/backends/vision_classification.py`
- **Package:** `pip install transformers torchvision accelerate`
- **Best For:** Image classification with HuggingFace models and timm
- **Supported Tasks:** vision/classification

**Features:**

- Uses HF `Trainer` with `AutoModelForImageClassification`
- Supports timm models via HuggingFace
- Auto image processor from model config
- Freeze backbone option (`model.freeze_vision: true`)
- Evaluation accuracy computed during training
- Model input shape and transform pipeline logging
- Rich progress callback integration (same TUI as text training)
- tqdm suppression to prevent TUI interference

#### Ultralytics Backend

- **Module:** `src/forgeml/backends/ultralytics.py`
- **Package:** `pip install ultralytics`
- **Best For:** YOLOv8 object detection
- **Supported Tasks:** vision/object_detection

**Features:**

- YOLOv8 model training via the Ultralytics API
- AGPL-3.0 license warning displayed before training
- Uses `ForgeProgressDisplay` (standalone Rich progress, not HF Trainer)
- Auto device detection (CUDA, MPS, CPU)

**License Note:** The Ultralytics library is licensed under AGPL-3.0. ForgeML displays a license warning panel before Ultralytics training begins.

#### Diffusers Backend

- **Module:** `src/forgeml/backends/diffusers.py`
- **Package:** `pip install diffusers accelerate`
- **Best For:** SDXL LoRA and DreamBooth image generation
- **Supported Tasks:** vision/generation

**Features:**

- LoRA and DreamBooth fine-tuning with custom training loop
- VAE loading and text encoder handling
- Optional prior preservation for DreamBooth
- Step-based training (not epoch-based)
- Uses `ForgeProgressDisplay` (standalone Rich progress, not HF Trainer)
- Auto device detection (CUDA, MPS, CPU)

#### Whisper Backend

- **Module:** `src/forgeml/backends/whisper.py`
- **Package:** `pip install forgeml[audio]` (transformers, librosa, jiwer)
- **Best For:** Automatic speech recognition fine-tuning
- **Supported Tasks:** audio/asr

**Features:**

- Fine-tunes OpenAI Whisper models (tiny, base, small, medium, large-v3)
- Uses HF `Seq2SeqTrainer` for sequence-to-sequence training
- Automatic audio preprocessing (16kHz resampling, feature extraction)
- WER (Word Error Rate) evaluation during training
- Language-specific fine-tuning support
- LoRA support for efficient fine-tuning

#### Audio Classification Backend

- **Module:** `src/forgeml/backends/audio_classification.py`
- **Package:** `pip install forgeml[audio]`
- **Best For:** Audio event detection, scene classification, speaker identification
- **Supported Tasks:** audio/classification

**Features:**

- Uses HF `Trainer` with `AutoModelForAudioClassification`
- Automatic feature extractor from model config
- Evaluation accuracy during training
- Rich progress callback integration

#### LLaVA Backend

- **Module:** `src/forgeml/backends/llava.py`
- **Package:** `pip install forgeml[multimodal]` (transformers, pillow)
- **Best For:** Vision-language model fine-tuning
- **Supported Tasks:** multimodal/vlm

**Features:**

- Fine-tunes LLaVA-style vision-language models
- Processes interleaved image-text data
- LoRA support for efficient fine-tuning
- Auto image processor and tokenizer configuration
- Supports image captioning and visual QA tasks

#### sklearn Backend

- **Module:** `src/forgeml/backends/sklearn_backend.py`
- **Package:** `pip install forgeml[ml]` (scikit-learn)
- **Best For:** Traditional ML classification and regression
- **Supported Tasks:** tabular/classification, tabular/regression

**Supported Estimators:**

| Name | Class | Type |
|------|-------|------|
| random_forest | RandomForestClassifier/Regressor | Ensemble |
| gradient_boosting | GradientBoostingClassifier/Regressor | Ensemble |
| svm | SVC/SVR | Kernel |
| logistic_regression | LogisticRegression | Linear |
| knn | KNeighborsClassifier/Regressor | Instance-based |

**Features:**

- Auto-detection of classification vs. regression from task type
- Hyperparameter pass-through from config
- Model serialization (joblib)
- Feature importance extraction

#### XGBoost Backend

- **Module:** `src/forgeml/backends/xgboost_backend.py`
- **Package:** `pip install forgeml[xgboost]`
- **Best For:** High-performance gradient boosting
- **Supported Tasks:** tabular/classification, tabular/regression

**Features:**

- GPU acceleration support (`tree_method: "gpu_hist"`)
- Early stopping with configurable patience
- Feature importance (gain, weight, cover)
- Custom objective functions support

#### LightGBM Backend

- **Module:** `src/forgeml/backends/lightgbm_backend.py`
- **Package:** `pip install forgeml[lightgbm]`
- **Best For:** Fast gradient boosting on large datasets
- **Supported Tasks:** tabular/classification, tabular/regression

**Features:**

- Histogram-based algorithm for faster training
- Leaf-wise growth strategy
- Categorical feature support
- Early stopping support

#### CatBoost Backend

- **Module:** `src/forgeml/backends/catboost_backend.py`
- **Package:** `pip install forgeml[catboost]`
- **Best For:** Datasets with categorical features
- **Supported Tasks:** tabular/classification, tabular/regression

**Features:**

- Native categorical feature handling (no encoding needed)
- Ordered boosting to reduce overfitting
- GPU acceleration support
- Built-in feature importance

#### Prophet Backend

- **Module:** `src/forgeml/backends/prophet_backend.py`
- **Package:** `pip install forgeml[timeseries]` (prophet)
- **Best For:** Time series forecasting with seasonality
- **Supported Tasks:** tabular/timeseries

**Features:**

- Automatic seasonality detection (daily, weekly, yearly)
- Holiday and special event support
- Trend changepoint detection
- Uncertainty intervals
- Cross-validation with configurable horizons

#### Torchtune Backend

- **Module:** `src/forgeml/backends/torchtune_backend.py`
- **Package:** `pip install forgeml[torchtune]`
- **Best For:** Native PyTorch fine-tuning with recipe-based config translation
- **Priority:** 70
- **Supported Tasks:** text/chat, text/instruction, text/dpo, text/completion, text/code, text/ner, text/summarization, text/translation, text/qa

**Features:**

- Recipe-based config translation (ForgeML config → torchtune recipe format)
- Native PyTorch training loop (no HF Trainer dependency)
- Supports LoRA and full fine-tuning
- Automatic recipe selection from task type and config
- Integration with torchtune's dataset processors

#### Axolotl Backend

- **Module:** `src/forgeml/backends/axolotl.py`
- **Package:** `pip install forgeml[axolotl]`
- **Best For:** Multi-GPU training with DeepSpeed/FSDP support
- **Priority:** 80
- **Supported Tasks:** All 12 text tasks (chat, instruction, dpo, completion, rlhf, kto, orpo, code, ner, summarization, translation, qa)

**Features:**

- DeepSpeed ZeRO Stage 1/2/3 integration
- FSDP (Fully Sharded Data Parallel) support
- Multi-node distributed training
- Config translation from ForgeML YAML to Axolotl YAML format
- LoRA and QLoRA support
- Flash Attention 2 integration
- Automatic dataset format detection

### Backend Selection

**Auto-Selection Logic:**

Auto-selection is now fully dynamic based on `ClassVar` attributes:

```python
if backend == "auto":
    modality = task_type.split("/")[0]
    # Build priority list from all registered backends for this modality
    candidates = sorted(
        [b for b in ALL_BACKENDS if task_type in b.supported_tasks],
        key=lambda b: b.priority  # Lower priority number = tried first
    )
    for backend_cls in candidates:
        if backend_cls.check_requirements():
            return backend_cls
```

**Text modality priority (by `priority` ClassVar):**

| Priority | Backend | Name |
|----------|---------|------|
| 50 | Unsloth | unsloth |
| 60 | TRL | trl |
| 60 | TRL-DPO | trl-dpo |
| 60 | TRL-PPO | trl-ppo |
| 60 | TRL-KTO | trl-kto |
| 60 | TRL-ORPO | trl-orpo |
| 70 | Torchtune | torchtune |
| 80 | Axolotl | axolotl |
| 100 | Sentence-Transformers | sentence-transformers |

**Vision modality priority:** vision-classification → ultralytics → diffusers

**Audio modality priority:** whisper → audio-classification

**Multimodal modality priority:** llava

**Tabular modality priority:** xgboost → lightgbm → catboost → sklearn → prophet

**Manual Selection:**

```yaml
backend: "unsloth"               # Force Unsloth
backend: "trl"                   # Force TRL
backend: "torchtune"             # Force Torchtune
backend: "axolotl"               # Force Axolotl
backend: "vision-classification" # Force vision classification
backend: "diffusers"             # Force diffusers
backend: "whisper"               # Force Whisper
backend: "sklearn"               # Force sklearn
backend: "xgboost"              # Force XGBoost
backend: "prophet"              # Force Prophet
```

**Backend-specific options:**

```yaml
backend: "torchtune"
backend_config:
  recipe: "full_finetune"        # Torchtune recipe name
  compile: true                  # torch.compile
```

### Backend Registry

```python
from forgeml.backends.registry import get_backend, get_for_task

# Get by name
backend = get_backend("unsloth")

# Auto-select for task (uses priority-based ordering)
backend = get_for_task("text/chat")
backend = get_for_task("vision/classification")
```

**Registration:**

Backends self-register via `register_backend()` at module level. All backend modules under `src/forgeml/backends/` are auto-discovered via `pkgutil`. Each backend declares `extra_name` and `priority` as `ClassVar` attributes.

**Plugin Backends:**

Third-party backends can register via `importlib.metadata` entry points:

```toml
# In the plugin's pyproject.toml
[project.entry-points."forgeml.backends"]
my_backend = "my_package.backend:MyBackend"
```

Plugin backends are discovered at registry scan time and loaded when explicitly activated via `forge plugin activate`.

---

## Data Pipeline

```mermaid
flowchart TD
    subgraph Sources
        A1[HuggingFace Hub]
        A2[Local Files]
        A3[CSV / Parquet]
        A4[ImageFolder / COCO / YOLO]
        A5[CommonVoice / LibriSpeech]
    end

    subgraph Loaders
        B1[Text Loader<br/>loader.py]
        B2[Vision Loader<br/>vision_loader.py]
        B3[Audio Loader<br/>audio_loader.py]
        B4[Multimodal Loader<br/>multimodal_loader.py]
        B5[Tabular Loader<br/>tabular_loader.py]
    end

    subgraph Processing
        C1[Format Validation]
        C2[Data Augmentation<br/>augmentation.py]
        C3[Quality Validation<br/>cleanlab_validation.py]
        C4[Version Tracking<br/>versioning.py / DVC]
    end

    subgraph Output
        D[Processed Dataset]
    end

    A1 --> B1 & B2 & B3 & B4 & B5
    A2 --> B1 & B2 & B3
    A3 --> B5
    A4 --> B2
    A5 --> B3

    B1 & B2 & B3 & B4 & B5 --> C1
    C1 --> C2
    C2 --> C3
    C1 -.-> C4
    C3 --> D
```

### Text Data Formats

```python
from forgeml.data.formats import DataFormat

class DataFormat(str, Enum):
    CHATML = "chatml"           # messages: [{role, content}, ...]
    ALPACA = "alpaca"           # instruction, input, output
    SHAREGPT = "sharegpt"       # conversations: [{from, value}, ...]
    DPO_PAIRS = "dpo_pairs"     # prompt, chosen, rejected
    COMPLETION = "completion"   # text
```

### Column Requirements

| Format | Required Columns | Optional |
|--------|------------------|----------|
| ChatML | messages | - |
| Alpaca | instruction, output | input |
| ShareGPT | conversations | - |
| DPO | prompt, chosen, rejected | - |
| Completion | text | - |

### Data Loading

```python
from forgeml.data.loader import load_training_data

dataset = load_training_data(config.dataset)
```

**Sources:**

- Hugging Face Hub: `name="dataset/name"`
- Local files: `path="./data/train.jsonl"`
- Supported formats: JSONL, Parquet, CSV

### Data Validation

```python
from forgeml.data.validation import validate_dataset, DatasetStats

stats: DatasetStats = validate_dataset(dataset, format="chatml")
# stats.num_samples
# stats.num_columns
# stats.warnings
```

### Data Processing

```python
from forgeml.data.processors import process_dataset

processed = process_dataset(dataset, config)
```

### Vision Data Pipeline

**Module:** `src/forgeml/data/vision_loader.py`

The vision data pipeline handles image dataset loading, validation, and format conversion for all vision backends.

#### VisionDataFormat

```python
class VisionDataFormat(str, Enum):
    IMAGE_FOLDER = "image_folder"   # class_name/image.jpg structure
    COCO = "coco"                   # COCO JSON annotation format
    YOLO = "yolo"                   # YOLO txt annotation format
```

#### VisionLoader

The `VisionLoader` class provides unified loading for all vision data formats:

```python
from forgeml.data.vision_loader import VisionLoader, VisionDataFormat

loader = VisionLoader()
data = loader.load_vision_data(
    path="./data/images",
    fmt=VisionDataFormat.IMAGE_FOLDER,
    validate=True,
    show_progress=True,
)
```

**Supports loading from:**

- Local ImageFolder directory (class subdirectories)
- COCO JSON annotations
- YOLO text annotations
- HuggingFace Hub vision datasets (via `source_type="huggingface"`)

#### HuggingFace Vision Dataset Support

```python
from forgeml.data.vision_loader import load_hf_vision_dataset_with_size_check

dataset, size = load_hf_vision_dataset_with_size_check(
    dataset_name="food101",
    split="train",
    size_threshold_bytes=1_000_000_000,  # 1 GB
    yes=False,
)
```

**Features:**

- Size estimation before download (prompts user for large datasets > 1 GB)
- Streaming mode for partial downloads
- Stratified sampling with `min_per_class` and `num_classes` for balanced subsets
- Extraction to ImageFolder format on disk via `extract_hf_vision_to_disk()`
- Supports gated datasets with `HF_TOKEN` authentication

#### Dataset Metadata

```python
from forgeml.data.vision_loader import get_hf_dataset_info

info = get_hf_dataset_info("mnist")
# Returns dict with size estimates, splits, features
```

#### Image Validation and Statistics

```python
@dataclass
class ImageStats:
    total_images: int = 0
    valid_images: int = 0
    corrupt_images: int = 0
    format_distribution: dict[str, int]   # {"JPEG": 500, "PNG": 100}
    resolutions: list[tuple[int, int]]
    min_resolution: tuple[int, int] | None
    max_resolution: tuple[int, int] | None
    avg_width: float = 0.0
    avg_height: float = 0.0
    corrupt_files: list[str]
    warnings: list[str]
```

**Features:**

- Scans all images and reports dimensions (min, max, average)
- Detects corrupt images
- Reports format distribution (JPEG, PNG, etc.)
- Source image dimension reporting in training logs

### Audio Data Pipeline

**Module:** `src/forgeml/data/audio_loader.py`

Handles loading and preprocessing of audio datasets for ASR and classification tasks.

**Supported Formats:**

| Format | Description | Example |
|--------|-------------|---------|
| CommonVoice | Mozilla Common Voice format | `google/fleurs` |
| LibriSpeech | LibriSpeech format | `librispeech_asr` |
| HF Hub | Any HF audio dataset | `username/my-audio-dataset` |
| Local | Local audio files in directories | `./data/audio/` |

**Features:**

- Automatic audio resampling to 16kHz
- Feature extraction via Whisper/Wav2Vec2 processors
- Train/validation/test split support
- Audio format validation (WAV, MP3, FLAC, OGG)
- Transcript normalization for ASR

### Tabular Data Pipeline

**Module:** `src/forgeml/data/tabular_loader.py`

Handles loading and preprocessing of tabular datasets for classical ML.

**Supported Input Formats:**

- CSV files (`.csv`)
- Parquet files (`.parquet`)
- HuggingFace datasets with tabular data

**Features:**

- Automatic missing value imputation (mean/median/mode)
- Categorical feature encoding (label encoding, one-hot encoding)
- Feature/target column specification
- Train/test split with optional stratification
- Numeric feature normalization (standard scaling, min-max)
- Column type inference

### Data Augmentation

**Module:** `src/forgeml/data/augmentation.py`

Provides data augmentation pipelines for image, audio, and text data.

**Configuration:**

```yaml
augmentation:
  enabled: true
  image:
    - type: random_crop
      size: [224, 224]
    - type: horizontal_flip
      probability: 0.5
    - type: color_jitter
      brightness: 0.2
      contrast: 0.2
  audio:
    - type: time_stretch
      rate_range: [0.8, 1.2]
    - type: pitch_shift
      semitone_range: [-2, 2]
    - type: noise_injection
      snr_range: [10, 30]
  text:
    - type: synonym_replacement
      probability: 0.1
    - type: back_translation
      language: "de"
```

**Requirements:** `pip install forgeml[augmentation]`

### Data Versioning (DVC)

**Module:** `src/forgeml/data/versioning.py`

Thin wrapper around DVC for dataset versioning and tracking.

**Features:**

- Initialize DVC in a project (`dvc init`)
- Track data files and directories (`dvc add`)
- Push/pull data to/from remote storage
- Status checking for tracked files
- Integration with Git for version control

**Requirements:** `pip install forgeml[dvc]`

### Data Quality Validation (Cleanlab)

**Module:** `src/forgeml/data/cleanlab_validation.py`

Integration with Cleanlab for automatic dataset quality assessment.

**Features:**

- Label error detection with confidence scores
- Near-duplicate identification
- Outlier detection
- Class overlap analysis
- Summary statistics and actionable recommendations

**Requirements:** `pip install forgeml[cleanlab]`

---

## LLaMA.cpp Integration

### Binary Management

**Manager:** `src/forgeml/llamacpp/manager.py`

```python
from forgeml.llamacpp.manager import LlamaCppManager

manager = LlamaCppManager()
manager.bin_dir  # Path to binaries
manager.is_installed()  # Check if installed
manager.download_binaries()  # Download latest release
manager.get_binary_path("llama-quantize")
```

**Installation Location:**

- Windows: `%LOCALAPPDATA%\forgeml\llamacpp\`
- Linux/macOS: `~/.local/share/forgeml/llamacpp/`

### Conversion

**Module:** `src/forgeml/llamacpp/converter.py`

```python
from forgeml.llamacpp.converter import convert_to_gguf

result = convert_to_gguf(
    model_path=Path("./output"),
    output_path=Path("model.gguf"),
    output_type="f16",
    convert_script=Path("convert_hf_to_gguf.py")
)
# result.output_path
# result.file_size
# result.duration
```

### Quantization

```python
from forgeml.llamacpp.converter import quantize_gguf
from forgeml.llamacpp.types import QuantType

result = quantize_gguf(
    input_path=Path("model.gguf"),
    output_path=Path("model-q4_k_m.gguf"),
    quant_type=QuantType.Q4_K_M,
    quantize_binary=Path("llama-quantize")
)
```

### QuantType Enum

```python
from forgeml.llamacpp.types import QuantType

# Parse from string
qt = QuantType.from_string("q4_k_m")

# Access properties
qt.type_name      # "q4_k_m"
qt.description    # "4-bit quantization medium (k-quants)"
qt.size_ratio     # 0.148 (relative to FP32)
```

---

## Serving and Chat (llama.cpp / Ollama)

### LLaMA.cpp Server

**Module:** `src/forgeml/llamacpp/server.py`

```python
from forgeml.llamacpp.server import LlamaCppServer

server = LlamaCppServer()
server.start(
    model_path=Path("model.gguf"),
    port=8080,
    ctx_size=2048,
    gpu_layers=-1  # -1 for all layers
)

server.wait_until_ready(timeout=60.0)
server.base_url  # http://localhost:8080
server.is_running
server.stop()
```

### Ollama Integration

**Module:** `src/forgeml/llamacpp/ollama.py`

```python
from forgeml.llamacpp.ollama import (
    check_ollama_installed,
    create_ollama_model,
    detect_template
)

# Check if Ollama is installed
if check_ollama_installed():
    # Auto-detect template from filename
    template = detect_template("llama-3-8b-chat")
    # Returns: "llama3", "mistral", "chatml", etc.

    # Create model
    create_ollama_model(
        name="my-model",
        model_path=Path("model.gguf"),
        template="chatml"
    )
```

### Chat Session

**Module:** `src/forgeml/llamacpp/chat.py`

```python
from forgeml.llamacpp.chat import ChatSession

session = ChatSession(
    base_url="http://localhost:8080",
    system_prompt="You are a helpful assistant."
)

# Send message and stream response
response = session.send_message("Hello!")

# Handle special commands
result = session.handle_command("/clear")  # Returns "Cleared conversation history"
result = session.handle_command("/system New prompt")  # Returns confirmation
result = session.handle_command("/exit")  # Returns None
```

---

## Hardware Detection

### HardwareInfo

**Module:** `src/forgeml/hardware/types.py`

```python
from dataclasses import dataclass

@dataclass
class GPUInfo:
    name: str
    vram_total_mb: int
    vram_available_mb: int
    cuda_version: str | None
    compute_capability: str | None

@dataclass
class HardwareInfo:
    cpu_name: str
    cpu_cores: int
    ram_total_mb: int
    ram_available_mb: int
    gpus: list[GPUInfo]
    has_gpu: bool
    total_vram_mb: int
    available_vram_mb: int
```

### Detection

**Module:** `src/forgeml/hardware/detection.py`

```python
from forgeml.hardware.detection import detect_hardware

hw = detect_hardware()
print(f"CPU: {hw.cpu_name}")
print(f"RAM: {hw.ram_total_mb} MB")
for gpu in hw.gpus:
    print(f"GPU: {gpu.name} ({gpu.vram_total_mb} MB VRAM)")
```

### Recommendations

**Module:** `src/forgeml/hardware/matrix.py`

```python
from forgeml.hardware.matrix import get_recommendations

rec = get_recommendations(hw, task_type="sft")
# rec.max_model_params    # "7B"
# rec.suggested_models    # ["unsloth/Llama-3.2-3B", ...]
# rec.max_batch_size      # 4
# rec.quant_level         # "4-bit"
# rec.max_seq_length      # 2048
# rec.notes               # "Suitable for SFT training"
```

---

## Evaluation System

**Module:** `src/forgeml/evaluation/`

ForgeML provides a pluggable evaluation framework for measuring model quality.

### BaseEvaluator

All evaluators implement the `BaseEvaluator` abstract class:

```python
from forgeml.evaluation.base import BaseEvaluator
from forgeml.evaluation.results import EvalResult

class BaseEvaluator(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Return evaluator name (e.g. 'lm-eval', 'gguf-perplexity')."""

    @abstractmethod
    def evaluate(self, model_path: str, **kwargs) -> EvalResult:
        """Run evaluation and return results."""

    def format_results(self, result: EvalResult) -> Table:
        """Format results as a Rich table for display."""
```

### EvalResult

```python
@dataclass
class EvalResult:
    task_name: str                    # Benchmark suite name
    metrics: dict[str, float]         # Metric name → value
    model_path: str = ""
    timestamp: str = ""               # ISO-format timestamp
    duration_seconds: float = 0.0
```

### lm-eval-harness Wrapper

**Module:** `src/forgeml/evaluation/lm_eval.py`

Wraps EleutherAI's lm-evaluation-harness for standardised LLM benchmarking.

```python
from forgeml.evaluation.lm_eval import LMEvalEvaluator, list_available_tasks

# List available benchmark tasks
tasks = list_available_tasks()
# Returns: ["arc_challenge", "arc_easy", "hellaswag", "mmlu", ...]

# Run evaluation
evaluator = LMEvalEvaluator()
result = evaluator.evaluate(
    model_path="./output",
    tasks=["arc_challenge", "hellaswag"],
    batch_size="auto",
    num_fewshot=0,
)
```

**Features:**

- Uses `lm_eval.simple_evaluate()` Python API
- Lazy-imports `lm_eval` only when evaluation is called
- Falls back to a static list of common benchmarks when lm_eval is not installed
- Rich table output with per-task metric breakdown

### GGUF Perplexity / Benchmark

**Module:** `src/forgeml/evaluation/perplexity.py`

Uses llama.cpp binaries (`llama-perplexity`, `llama-bench`) for GGUF model evaluation.

**Perplexity Measurement:**

- Runs `llama-perplexity` binary against a GGUF file
- Reports perplexity score over a test corpus

**Model Benchmarking (gguf-compare):**

- Runs `llama-bench` to compare inference speed and memory usage across GGUF models
- Side-by-side comparison of multiple quantization levels

**Requirements:** llama.cpp binaries must be installed (`forge convert gguf --install-llamacpp`).

### Audio Evaluation

**Module:** `src/forgeml/evaluation/audio_eval.py`

Evaluates audio models with task-appropriate metrics.

**ASR Metrics (audio/asr):**

| Metric | Description |
|--------|-------------|
| WER | Word Error Rate (lower is better) |
| CER | Character Error Rate (lower is better) |

**Classification Metrics (audio/classification):**

| Metric | Description |
|--------|-------------|
| Accuracy | Overall classification accuracy |
| F1 Score | Weighted F1 score |
| Confusion Matrix | Per-class confusion matrix |

**Requirements:** `pip install forgeml[audio]` (installs `jiwer` for WER/CER)

### ML Evaluation

**Module:** `src/forgeml/evaluation/ml_eval.py`

Evaluates classical ML models with comprehensive metrics.

**Classification Metrics:**

| Metric | Description |
|--------|-------------|
| Accuracy | Overall accuracy |
| F1 (macro/micro/weighted) | F1 scores with different averaging |
| AUC-ROC | Area under ROC curve (binary/multi-class) |
| Confusion Matrix | Per-class confusion matrix |

**Regression Metrics:**

| Metric | Description |
|--------|-------------|
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| R² | Coefficient of determination |
| Explained Variance | Explained variance ratio |

### VLM Evaluation

**Module:** `src/forgeml/evaluation/vlm_eval.py`

Integration with VLMEvalKit for vision-language model evaluation.

**Features:**

- Supports standard VLM benchmarks
- Image captioning quality metrics (CIDEr, BLEU, METEOR)
- Visual QA accuracy
- Lazy-imports VLMEvalKit

---

## Publishing

**Module:** `src/forgeml/publishing/`

### HuggingFace Hub Publishing

**Module:** `src/forgeml/publishing/hub.py`

Upload trained models to the HuggingFace Hub with chunked upload and resume support.

```python
from forgeml.publishing.hub import publish_to_hub

url = publish_to_hub(
    model_path="./output",
    repo_id="username/my-model",
    private=False,
    commit_message="Upload model via ForgeML",
)
# Returns: "https://huggingface.co/username/my-model"
```

**Features:**

- Chunked upload via `HfApi.upload_folder()` with automatic resume
- Token auto-detection from `HF_TOKEN` env var or `huggingface-cli login` cache
- Token validation (checks for write access, rejects read-only tokens)
- Repository auto-creation if it does not exist
- File count and total size reporting before upload

### Model Card Generation

**Module:** `src/forgeml/publishing/model_card.py`

Automatically generates enhanced, per-modality HuggingFace model cards (README.md).

**Generated Card Includes:**

- YAML front matter (model metadata for HF Hub search/filter)
- Per-modality usage templates (text generation, vision classification, audio ASR, multimodal, tabular)
- Training settings table (task, base model, backend, hyperparameters)
- Dataset information (path, format, split)
- Training metrics (if available)
- Auto-detected hardware information (GPU name, VRAM, CUDA version)
- Modality-specific usage code snippets
- License information

**Standalone generation:**

```bash
forge publish modelcard --model ./output
```

---

## Export

**Module:** `src/forgeml/export/`

### BaseExporter

All exporters implement the `BaseExporter` abstract class:

```python
from forgeml.export.base import BaseExporter

class BaseExporter(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Return exporter name (e.g. 'onnx')."""

    @abstractmethod
    def export(self, model_path, output_path, **kwargs) -> Path:
        """Export a model to the target format."""

    def validate(self, model_path) -> bool:
        """Validate that a model can be exported."""
```

### ONNX Export

**Module:** `src/forgeml/export/onnx.py`

Export HuggingFace models to ONNX format using the `optimum` library.

```python
from forgeml.export.onnx import ONNXExporter

exporter = ONNXExporter()
output = exporter.export(
    model_path="./output",
    output_path="./output-onnx",
    opset_version=17,
    quantize=False,
)
```

**Features:**

- Supports text models (causal LM) and vision models (classification, detection, generation)
- Uses `optimum.exporters.onnx.main_export()` for reliable export
- Optional dynamic quantization after export
- Pre-export validation (checks for config.json, model files)
- Configurable ONNX opset version (default: 17)

**Requirements:** `pip install forgeml[onnx]` (installs `optimum`)

### ML ONNX Export

**Module:** `src/forgeml/export/ml_onnx_export.py`

Export classical ML models (scikit-learn, XGBoost, LightGBM, CatBoost) to ONNX format.

```python
from forgeml.export.ml_onnx_export import MLONNXExporter

exporter = MLONNXExporter()
output = exporter.export(
    model_path="./output/model.joblib",
    output_path="./output/model.onnx",
)
```

**Features:**

- Supports scikit-learn models via `skl2onnx`
- Supports XGBoost/LightGBM/CatBoost via `onnxmltools`
- Automatic model type detection
- Input shape inference from model metadata
- ONNX model validation after export

**Requirements:** `pip install forgeml[ml-onnx]` (installs `skl2onnx`, `onnxmltools`)

### CoreML Export

**Module:** `src/forgeml/export/coreml.py`

Export HuggingFace models to Apple CoreML format for on-device inference.

```python
from forgeml.export.coreml import CoreMLExporter

exporter = CoreMLExporter()
output = exporter.export(
    model_path="./output",
    output_path="./output.mlpackage",
    precision="float16",
)
```

**Features:**

- macOS-only (validates platform before export)
- float16 and float32 precision options
- Exports via `coremltools.convert()`
- Pre-export validation (checks for model files)

**Requirements:** `pip install forgeml[coreml]` (installs `coremltools`)

### TFLite Export

**Module:** `src/forgeml/export/tflite.py`

Export models to TensorFlow Lite format for mobile/edge deployment.

```python
from forgeml.export.tflite import TFLiteExporter

exporter = TFLiteExporter()
output = exporter.export(
    model_path="./output",
    output_path="./output.tflite",
    quantize=True,
    delegate="gpu",
)
```

**Features:**

- PyTorch → ONNX → TFLite conversion pipeline
- Post-training quantization support (int8, float16)
- Delegate selection: GPU, NNAPI (Android), Hexagon (Qualcomm)
- Automatic ONNX intermediate export
- Model validation after export

**Requirements:** `pip install forgeml[tflite]` (installs `tensorflow`, `tf2onnx`, `onnx`)

---

## Serving Backends

**Module:** `src/forgeml/serving/`

Phase 4 introduces a serving abstraction layer for high-throughput and demo serving.

### BaseServingBackend

Abstract base class for all serving backends:

```python
from forgeml.serving.base import BaseServingBackend

class BaseServingBackend(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def start(self, model_path, **kwargs) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @property
    @abstractmethod
    def is_running(self) -> bool: ...
```

### vLLM Server

**Module:** `src/forgeml/serving/vllm_server.py`

High-throughput LLM serving with OpenAI-compatible API.

**Features:**

- Continuous batching with PagedAttention
- Tensor parallelism for multi-GPU
- OpenAI-compatible API endpoints
- Subprocess management with health checks
- Linux-only (validates platform)

**Requirements:** `pip install forgeml[vllm]`

### Gradio Demo Generator

**Module:** `src/forgeml/serving/gradio_demo.py`

Auto-generates task-specific web demos.

**Features:**

- 7 task-specific Gradio interfaces (text, vision classification, object detection, ASR, audio classification, multimodal, tabular)
- Auto-detection of task type from model config
- Customizable interface elements
- Shareable public links via `share=True`

**Requirements:** `pip install forgeml[gradio]`

---

## Plugin System

**Module:** `src/forgeml/plugins.py`, `src/forgeml/cli/plugin.py`

ForgeML supports third-party backend plugins via Python entry points.

### Plugin Architecture

```mermaid
flowchart LR
    A[Third-party Package] -->|entry_points| B[importlib.metadata]
    B --> C[Plugin Discovery]
    C --> D{Activated?}
    D -->|Yes| E[Load Backend Class]
    D -->|No| F[Skip]
    E --> G[Backend Registry]
    G --> H[Available for Training]
```

### Creating a Plugin

1. Create a backend class extending `BaseBackend`:

```python
from forgeml.backends.base import LLMBackend

class MyCustomBackend(LLMBackend):
    extra_name: ClassVar[str] = "my-plugin"
    priority: ClassVar[int] = 90

    @property
    def name(self) -> str:
        return "my-custom"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction"]

    def check_requirements(self) -> bool: ...
    def train(self, config, dataset, callbacks=None) -> TrainResult: ...
```

2. Register via entry point in `pyproject.toml`:

```toml
[project.entry-points."forgeml.backends"]
my_custom = "my_package.backend:MyCustomBackend"
```

3. Install and activate:

```bash
pip install my-forgeml-plugin
forge plugin activate my_custom
```

### Plugin Management

- **Discovery:** Scans `importlib.metadata.entry_points(group="forgeml.backends")`
- **Activation:** Stored in `~/.forgeml/plugins.json` (explicit opt-in for security)
- **Validation:** Checks that plugin class extends `BaseBackend`
- **Scaffold:** `forge plugin init my-plugin` generates a complete plugin project

### Security Model

- Plugins are **not loaded by default** — they must be explicitly activated
- The activation file (`plugins.json`) is user-controlled
- Plugin classes are validated against `BaseBackend` before registration
- Plugin entry points cannot override built-in backends

---

## Pipeline Runner

**Modules:** `src/forgeml/pipeline/`, `src/forgeml/config/pipeline.py`, `src/forgeml/cli/run.py`

The pipeline runner enables multi-step workflows defined in YAML. Steps execute in dependency order as a DAG with support for conditional execution, variable substitution, and resume.

### Pipeline Architecture

```mermaid
flowchart TD
    A[forge run pipeline.yaml] --> B[PipelineConfig]
    B --> C[DAG Engine]
    C --> D{Cycle Detection}
    D -->|Cycle Found| E[PipelineError]
    D -->|Valid DAG| F[Topological Sort]
    F --> G[Step Executor]

    G --> H{Resume Mode?}
    H -->|Yes| I[Load State JSON]
    I --> J[Skip Completed Steps]
    H -->|No| J

    J --> K[For Each Step]
    K --> L{When Condition?}
    L -->|Has Condition| M[Expression Evaluator]
    M -->|True| N[Execute Subprocess]
    M -->|False| O[Skip Step]
    L -->|No Condition| N

    N --> P{Exit Code}
    P -->|0| Q[Mark Completed]
    P -->|Non-zero| R[Mark Failed]
    Q --> S[Save State]
    R --> S
    S --> K

    subgraph Security
        M --> T[AST Parse Only]
        T --> U[Whitelist Node Types]
        U --> V[No eval/exec/compile]
    end
```

### Pipeline Configuration

```python
from forgeml.config.pipeline import PipelineConfig, PipelineStep

class PipelineStep(BaseModel):
    name: str                          # Step identifier (underscore_case)
    command: str                       # Command to execute
    args: list[str] = []              # Command arguments
    depends_on: list[str] = []        # Upstream step names
    when: str | None = None           # Conditional expression
    timeout: int | None = None        # Timeout in seconds
    env: dict[str, str] = {}          # Extra environment variables

class PipelineConfig(BaseModel):
    name: str                          # Pipeline name
    variables: dict[str, str] = {}    # Variable definitions
    steps: list[PipelineStep]         # Step definitions
```

### DAG Engine

**Module:** `src/forgeml/pipeline/engine.py`

Builds a directed acyclic graph from step dependencies and resolves execution order.

**Features:**

- Topological sort using Kahn's algorithm
- Cycle detection with clear error messages
- Dependency validation (missing step references)
- Parallel execution group identification

### Safe Expression Evaluator

**Module:** `src/forgeml/pipeline/expressions.py`

Evaluates `when` conditions safely using AST parsing — **no `eval()`, `exec()`, or `compile()`**.

**Supported Syntax:**

| Syntax | Example |
|--------|---------|
| Comparisons | `steps.train.exit_code == 0` |
| Boolean logic | `steps.train.exit_code == 0 and steps.eval.exit_code == 0` |
| Not operator | `not steps.train.failed` |
| Literals | `True`, `False`, `None`, integers, floats, strings |
| Dot notation | `steps.prepare_data.exit_code` |
| Parentheses | `(a == 1) or (b == 2)` |

**Security:** The evaluator parses expressions into an AST tree and walks only allowed node types (a strict whitelist). Function calls, subscripts, imports, lambdas, and all other syntax are rejected with `ExpressionError`.

### Step Executor

**Module:** `src/forgeml/pipeline/executor.py`

Executes individual pipeline steps as subprocesses.

**Features:**

- Subprocess execution with argument lists (no `shell=True`)
- Variable substitution in arguments (`${var_name}`)
- Stdout/stderr capture and logging
- Timeout enforcement
- Exit code tracking

### Pipeline State

**Module:** `src/forgeml/pipeline/state.py`

Tracks pipeline execution state in a JSON file for resume support.

**State File Format:**

```json
{
  "pipeline_name": "full-llm-pipeline",
  "started_at": "2026-01-15T10:30:00",
  "steps": {
    "prepare_data": {"status": "completed", "exit_code": 0, "duration": 45.2},
    "train": {"status": "running", "started_at": "2026-01-15T10:30:45"}
  }
}
```

**Features:**

- JSON-based state persistence
- Step-level status tracking (pending, running, completed, failed, skipped)
- Duration tracking per step
- Resume from last successful step
- Re-run failed steps

---

## Hyperparameter Search (Optuna)

**Module:** `src/forgeml/search/optuna_runner.py`

Config-driven hyperparameter optimization using Optuna, integrated with all training backends.

### Optuna Integration Flow

```mermaid
flowchart TD
    A[forge train llm --config] --> B{optuna.enabled?}
    B -->|No| C[Normal Training]
    B -->|Yes| D[OptunaSearchRunner]

    D --> E[Create Optuna Study]
    E --> F[For Each Trial 1..N]

    F --> G[Sample Hyperparameters]
    G --> H[Override Config Values]
    H --> I[backend.train]

    I --> J{HF Trainer?}
    J -->|Yes| K[Pruning Callback]
    K --> L{Trial Pruned?}
    L -->|Yes| M[Report & Skip]
    L -->|No| N[Complete Training]
    J -->|No| N

    N --> O[Report Metric]
    O --> P{More Trials?}
    P -->|Yes| F
    P -->|No| Q[Extract Best Trial]
    Q --> R[Report Best Hyperparameters]

    subgraph "Search Space"
        S[log_uniform: lr]
        T[categorical: batch_size]
        U[int: lora_r]
    end

    G -.-> S
    G -.-> T
    G -.-> U
```

### Configuration

```yaml
optuna:
  enabled: true
  n_trials: 20
  direction: minimize          # minimize or maximize
  metric: eval_loss            # metric to optimize
  sampler: tpe                 # tpe, random, cmaes
  pruner: median               # median, hyperband, none
  search_space:
    training.learning_rate:
      type: log_uniform
      low: 1e-5
      high: 1e-3
    training.batch_size:
      type: categorical
      choices: [4, 8, 16, 32]
    model.lora_r:
      type: int
      low: 4
      high: 64
      step: 4
```

### Search Space Types

| Type | Parameters | Description |
|------|------------|-------------|
| `uniform` | low, high | Uniform float distribution |
| `log_uniform` | low, high | Log-uniform float distribution |
| `int` | low, high, step | Integer distribution |
| `categorical` | choices | Categorical choices |

### Features

- Wraps any backend's `train()` method
- HF Trainer pruning callback for early trial stopping
- Study persistence (SQLite, in-memory)
- Best trial extraction with hyperparameter report
- Integration with all 5 training commands (`forge train llm/vision/audio/multimodal/ml`)
- Rich progress display with trial tracking

### Usage

Optuna is automatically detected when `optuna.enabled: true` is set in the config. The CLI automatically wraps the training loop:

```bash
# Normal training
forge train llm --config my-config.yaml

# With Optuna (same command — detected from config)
forge train llm --config my-config-with-optuna.yaml
```

**Requirements:** `pip install forgeml[optuna]`

---

## Agent-Friendly CLI

**Modules:** `src/forgeml/cli/callbacks.py`, `src/forgeml/cli/console.py`, `src/forgeml/cli/_error_handler.py`, `src/forgeml/cli/status.py`, `src/forgeml/cli/_run_id.py`

ForgeML's CLI is designed to be equally usable by humans (Rich formatting) and AI agents (structured JSON). Key mechanisms:

### Global State Propagation

Two module-level globals in `callbacks.py` control agent-friendly behavior:

- `json_mode: bool` — Set by `--json` flag. When true, all `success()`/`warning()`/`info()` calls in `console.py` are suppressed; commands emit structured JSON via `json_output()`.
- `non_interactive: bool` — Set by `--non-interactive`/`--batch` flag or auto-detected from `CI=true` env var. When true, all `typer.confirm()` and `beaupy.select()` calls are bypassed with defaults.

### JSON Output Helper

`console.py` provides `json_output(data: dict)` which serializes to stdout with `json.dumps(data, indent=2, default=str)`. The `default=str` handles datetime, Path, and other non-serializable types.

### Structured Error Handler

`_error_handler.py` provides the `@handle_errors` decorator applied to all command handlers. When `json_mode` is active, exceptions are caught and emitted as JSON to stderr:

```json
{"error": true, "code": 2, "type": "ConfigError", "message": "..."}
```

Exit codes are preserved from the `ForgeError.exit_code` attribute.

### Config Overrides (`--set`)

`config/loader.py` provides `parse_set_overrides()` which parses `--set key=value` pairs into nested dicts using dot-notation. Type coercion uses simple inference (int → float → bool → null → list → string) without YAML parsing. Overrides are merged via the existing `load_config(overrides=...)` parameter.

### Training Result Files

`TrainResult.save_json()` writes `train_result.json` to the output directory after every training run using atomic write (temp file + `os.replace()`). Contains status, metrics, duration, timestamps, and run_id.

### JSONL Progress

When `json_mode` is active or stdout is not a TTY, `TrainingProgressDisplay` emits JSONL events to stderr instead of Rich Live tables. Rate-limited to 1 line/second.

### Stdin Config

`load_config()` accepts `path="-"` to read from stdin. `yaml.safe_load()` handles both YAML and JSON input natively. Automatically enables `non_interactive` mode.

---

## Rich Training TUI

**Modules:** `src/forgeml/backends/rich_callback.py`, `src/forgeml/backends/progress.py`

ForgeML provides a Rich-based terminal UI for real-time training monitoring. Two implementations cover all backends:

### RichProgressCallback (HF Trainer Backends)

Used by backends that rely on the HuggingFace `Trainer` (Unsloth, TRL, TRL-RL, Vision Classification). Implements the `TrainerCallback` interface.

**Composite Display (three lines):**

1. **Progress bar** — spinner, percentage, step count (completed/total), ETA
2. **Metrics line** — loss, entropy, grad_norm, learning rate, epoch
3. **Sparkline loss trend** — Unicode block-character visualisation of loss history

**Eval metrics line** (shown when eval runs):

- eval_loss and eval_accuracy displayed in bold cyan

**Example output:**

```
 ⠋ Training (abc123) ████████████████░░░░░░░  72% (720/1000 steps) 0:05:30
   loss=0.3421 | grad_norm=1.2345 | lr=1.50e-04 | epoch=2.16/3
   [eval] eval_loss=0.4012 | eval_acc=89.2%
   Loss trend: ▇▆▅▅▄▃▃▂▂▂ (0.3421)
```

### RichTrainingSummaryCallback

Displays a consolidated summary panel at the end of training:

```
╭────────── Training Complete ──────────╮
│ Metric              Value             │
│ Run ID              abc123            │
│ Duration            12m 34s           │
│ Steps               1000              │
│ Epochs              3.0               │
│ Avg Training Loss   0.4521            │
│ Final Step Loss     0.3421            │
│ Loss Trend          ▇▅▃▂▂ ↓ -24.3%   │
│ Learning Rate       1.50e-04          │
│ Best Eval Accuracy  89.2%             │
│ Best Eval Loss      0.4012            │
╰───────────────────────────────────────╯
```

**Features:**

- Loss trend with percentage change (green for decreasing, red for rising, yellow for flat)
- Best eval accuracy and eval loss tracking
- Total duration formatting (seconds, minutes, hours)

### ForgeProgressDisplay (Non-HF Backends)

Used by backends with custom training loops (Ultralytics, Diffusers). Provides a standalone Rich display without depending on the HF Trainer callback system.

```python
from forgeml.backends.progress import ForgeProgressDisplay

progress = ForgeProgressDisplay(total_epochs=10, total_steps=1000)
progress.start()
for epoch in range(10):
    for step in range(100):
        loss = train_step()
        progress.update(step=step, epoch=epoch, loss=loss)
progress.stop()
```

**Features:**

- Epoch/step progress bar
- Loss display and timing information
- Additional custom metrics support
- Quiet mode suppression
- Optional run ID display

### HardwareMonitorCallback (Live Utilization)

**Module:** `src/forgeml/monitoring/hardware.py`

Renders a bordered panel with real-time GPU/CPU/RAM sparklines during training. Integrated into both `RichProgressCallback` and `ForgeProgressDisplay`.

```
╭──── Hardware ────╮
│ GPU  87%  ▅▆▇▇█  VRAM  14.2/16.0G  ▅▅▆▇▇ │
│ CPU  34%  ▃▃▄▃▃  RAM   12.1/32.0G  ▃▃▃▃▃ │
╰──────────────────╯
```

**Key details:**

- GPU detection runs eagerly at construction time with lazy retry on first `sample()`
- Default sample interval is 0.5s; display builders call `_maybe_sample()` on every Rich Live refresh for smooth updates
- Panel uses `rich.panel.Panel` with dim border for visual framing
- GPU metrics via pynvml (utilization) and torch.cuda (VRAM); CPU/RAM via psutil
- 60-sample history deques with 14-character Unicode sparklines

---

## Development Guide

### Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src/forgeml --cov-report=html

# Specific test file
pytest tests/unit/test_config.py -v

# Specific test
pytest tests/unit/test_config.py::test_load_config -v
```

### Code Quality

```bash
# Linting
ruff check src/forgeml/

# Fix auto-fixable issues
ruff check --fix src/forgeml/

# Formatting
ruff format src/forgeml/

# Type checking
mypy src/
```

### Adding a New Backend

1. Create file in `src/forgeml/backends/mybackend.py`
2. Implement `BaseBackend` with `ClassVar` attributes:

```python
from typing import ClassVar
from forgeml.backends.base import BaseBackend
from forgeml.backends.result import TrainResult

class MyBackend(BaseBackend):
    extra_name: ClassVar[str] = "mypackage"  # pip extra name
    priority: ClassVar[int] = 90              # Lower = higher priority

    @property
    def name(self) -> str:
        return "mybackend"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction"]

    def check_requirements(self) -> bool:
        try:
            import my_package
            return True
        except ImportError:
            return False

    def train(self, config, dataset, callbacks=None) -> TrainResult:
        # Implementation
        return TrainResult(
            model_path="...",
            checkpoint_path="...",
            duration_seconds=123.4,
            metrics={"loss": 0.5}
        )
```

3. Register at module level using `register_backend()`:

```python
from forgeml.backends.registry import register_backend

register_backend("mybackend", MyBackend)
```

The backend will be auto-discovered via `pkgutil` when the `forgeml.backends` package is scanned. The `extra_name` and `priority` ClassVars are read dynamically by the registry — no hardcoded maps needed.

For third-party backends, use the plugin system instead (see [Plugin System](#plugin-system)).

### Adding a New CLI Command

1. Create file in `src/forgeml/cli/mycommand.py`:

```python
import typer

my_app = typer.Typer(name="mycommand", help="Description")

@my_app.command("subcommand")
def my_subcommand(
    arg: str = typer.Option(..., "--arg", help="Description")
) -> None:
    """Command help text."""
    from forgeml.cli.console import console, success
    success(f"Got arg: {arg}")
```

2. Wire in `src/forgeml/cli/app.py`:

```python
from forgeml.cli.mycommand import my_app

def create_app() -> typer.Typer:
    app.add_typer(my_app, name="mycommand")
    return app
```

---

## Troubleshooting

### Common Errors

#### ConfigValidationError

```
Error: Config validation failed: 1 validation error for ForgeConfig
task.type
  Value error, Invalid task type format: 'chat'. Expected 'modality/subtask' [type=value_error]
```

**Solution:** Use correct format: `text/chat`, `text/instruction`, `text/dpo`, `text/kto`, `text/orpo`, `text/rlhf`, `text/code`, `text/embedding`, `text/ner`, `text/summarization`, `text/translation`, `text/qa`, `vision/classification`, `vision/object_detection`, `vision/generation`, `audio/asr`, `audio/classification`, `multimodal/vlm`, `tabular/classification`, `tabular/regression`, `tabular/timeseries`

#### BackendNotAvailableError

```
Backend 'unsloth' is not available. Install with: pip install unsloth
```

**Solution:** Install required extras: `pip install -e ".[unsloth]"`

**Common install extras:**

| Extra | Backends / Features |
|-------|---------|
| `unsloth` | Unsloth |
| `trl` | TRL, TRL-RL (PPO/KTO/ORPO) |
| `embeddings` | Sentence-Transformers |
| `vision` | Vision Classification |
| `ultralytics` | Ultralytics (YOLOv8) |
| `diffusion` | Diffusers |
| `audio` | Whisper, Audio Classification (librosa, jiwer) |
| `multimodal` | LLaVA (pillow) |
| `ml` | scikit-learn |
| `xgboost` | XGBoost |
| `lightgbm` | LightGBM |
| `catboost` | CatBoost |
| `timeseries` | Prophet |
| `augmentation` | nlpaug, audiomentations |
| `optuna` | Optuna HPO |
| `dvc` | DVC data versioning |
| `cleanlab` | Cleanlab data quality |
| `hub` | HuggingFace Hub publishing |
| `onnx` | ONNX export |
| `torchtune` | Torchtune backend |
| `axolotl` | Axolotl backend (DeepSpeed/FSDP) |
| `coreml` | CoreML export (macOS) |
| `tflite` | TFLite export |
| `vllm` | vLLM serving |
| `gradio` | Gradio demo interface |

#### LLaMACppNotInstalledError

```
llama.cpp binaries not installed. Run with --install-llamacpp
```

**Solution:** Add the `--install-llamacpp` flag to your command

#### DatasetFormatError

```
Dataset validation failed: Missing required column 'messages' for format 'chatml'
```

**Solution:** Ensure your data has the required columns for the specified format

#### OutOfMemoryError

```
CUDA out of memory. Tried to allocate X MB
```

**Solutions:**

1. Reduce batch size: `training.batch_size: 2`
2. Reduce sequence length: `training.max_seq_length: 1024`
3. Use gradient accumulation: `training.gradient_accumulation_steps: 8`
4. Enable quantization: `model.quantization: 4bit`

### Debug Mode

Enable verbose output:

```bash
forge -v train llm --config forge.yaml    # Verbose
forge -vv train llm --config forge.yaml   # Very verbose
```

### Getting Help

```bash
# Command help
forge --help
forge train --help
forge train llm --help

# Full documentation
cat docs/DOCUMENTATION.md
```

---

## API Reference

### Key Classes

#### ForgeConfig

Root configuration object validated from YAML.

**File:** `src/forgeml/config/models.py`

#### BaseBackend

Abstract base for training backends.

**File:** `src/forgeml/backends/base.py`

#### LLMBackend

Abstract base for LLM training backends. Extends BaseBackend with `merge_lora()` and `get_tokenizer()`.

**File:** `src/forgeml/backends/base.py`

#### VisionBackend

Abstract base for vision training backends. Extends BaseBackend.

**File:** `src/forgeml/backends/base.py`

#### AudioBackend

Abstract base for audio training backends. Extends BaseBackend.

**File:** `src/forgeml/backends/base.py`

#### MultimodalBackend

Abstract base for multimodal training backends. Extends BaseBackend.

**File:** `src/forgeml/backends/base.py`

#### TabularBackend

Abstract base for tabular/classical ML backends. Extends BaseBackend.

**File:** `src/forgeml/backends/base.py`

#### TrainResult

Training output with model path and metrics.

**File:** `src/forgeml/backends/result.py`

#### BaseEvaluator

Abstract base for model evaluators.

**File:** `src/forgeml/evaluation/base.py`

#### EvalResult

Evaluation output with metrics and metadata.

**File:** `src/forgeml/evaluation/results.py`

#### BaseExporter

Abstract base for model exporters.

**File:** `src/forgeml/export/base.py`

#### LlamaCppServer

Wrapper for llama.cpp server process.

**File:** `src/forgeml/llamacpp/server.py`

#### ChatSession

Interactive chat session handler.

**File:** `src/forgeml/llamacpp/chat.py`

#### HardwareInfo

Detected hardware information.

**File:** `src/forgeml/hardware/types.py`

#### VisionLoader

Vision dataset loading for ImageFolder, COCO, YOLO, and HF Hub formats.

**File:** `src/forgeml/data/vision_loader.py`

#### RichProgressCallback

Rich TUI progress callback for HF Trainer-based backends.

**File:** `src/forgeml/backends/rich_callback.py`

#### ForgeProgressDisplay

Standalone Rich progress display for non-HF backends.

**File:** `src/forgeml/backends/progress.py`

#### PipelineConfig

Pipeline configuration with steps, variables, and dependencies.

**File:** `src/forgeml/config/pipeline.py`

#### OptunaSearchRunner

Hyperparameter search runner wrapping Optuna.

**File:** `src/forgeml/search/optuna_runner.py`

#### AudioLoader

Audio dataset loader for CommonVoice, LibriSpeech, and HF Hub formats.

**File:** `src/forgeml/data/audio_loader.py`

#### TabularLoader

Tabular dataset loader for CSV, Parquet, and HF Hub formats.

**File:** `src/forgeml/data/tabular_loader.py`

#### TorchtuneBackend

Torchtune recipe-based training backend.

**File:** `src/forgeml/backends/torchtune_backend.py`

#### AxolotlBackend

Axolotl backend with DeepSpeed/FSDP support.

**File:** `src/forgeml/backends/axolotl.py`

#### CoreMLExporter

CoreML model exporter (macOS).

**File:** `src/forgeml/export/coreml.py`

#### TFLiteExporter

TFLite model exporter (PyTorch→ONNX→TFLite).

**File:** `src/forgeml/export/tflite.py`

#### BaseServingBackend

Abstract base for serving backends.

**File:** `src/forgeml/serving/base.py`

#### VLLMServer

vLLM high-throughput serving backend.

**File:** `src/forgeml/serving/vllm_server.py`

#### GradioDemo

Per-task Gradio web demo generator.

**File:** `src/forgeml/serving/gradio_demo.py`

#### PluginManager

Plugin discovery, validation, and activation.

**File:** `src/forgeml/plugins.py`

### Constants

**File:** `src/forgeml/constants.py`

| Constant | Value | Description |
|----------|-------|-------------|
| VERSION | "0.1.0" | Package version |
| FORGEML_HOME | `~/.local/share/forgeml` | Data directory |
| DEFAULT_CONFIG | "forge.yaml" | Default config filename |
| EXIT_OK | 0 | Success exit code |
| EXIT_CONFIG | 2 | Config error exit code |
| EXIT_BACKEND | 3 | Backend error exit code |
| EXIT_LLAMACPP | 6 | LLaMA.cpp error exit code |

### Exit Codes Reference

| Code | Name | Description |
|------|------|-------------|
| 0 | EXIT_OK | Success |
| 1 | EXIT_GENERAL | General error |
| 2 | EXIT_CONFIG | Configuration error |
| 3 | EXIT_BACKEND | Backend/training error |
| 4 | EXIT_NETWORK | Network error |
| 5 | EXIT_HARDWARE | Hardware detection error |
| 6 | EXIT_LLAMACPP | LLaMA.cpp binary/conversion error |
| 7 | EXIT_EVALUATION | Evaluation error |
| 8 | EXIT_PUBLISHING | Publishing error |
| 9 | EXIT_EXPORT | Export error |
| 10 | EXIT_AUDIO | Audio processing error |
| 11 | EXIT_DATA_PIPELINE | Data pipeline error (augmentation, versioning, validation) |
| 12 | EXIT_SEARCH | Hyperparameter search error (Optuna) |
| 13 | EXIT_PIPELINE | Pipeline runner error |
| 14 | EXIT_SERVING | Serving error (vLLM, Gradio) |
| 15 | EXIT_PLUGIN | Plugin error (discovery, activation, validation) |

---

*This documentation reflects ForgeML Phase 4 implementation. For updates and contributions, see the project repository.*
