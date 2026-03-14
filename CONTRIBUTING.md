# Contributing to ForgeML

Thank you for your interest in contributing to ForgeML! This guide will help you get set up and understand the project's conventions.

## Development Setup

### Prerequisites

- Python 3.10+
- Git
- NVIDIA GPU + CUDA toolkit (optional, for testing GPU backends)

### Clone and Install

```bash
# Clone the repository
git clone https://github.com/DiceSoft/ForgeML.git
cd ForgeML

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in editable mode with all dev dependencies
pip install -e ".[dev,all]"
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run tests with coverage
pytest --cov=src/forgeml --cov-report=html
```

### Linting and Formatting

```bash
# Lint code
ruff check src/forgeml/

# Auto-fix lint issues
ruff check src/forgeml/ --fix

# Format code
ruff format src/forgeml/

# Type check
mypy src/
```

## Project Structure

```
ForgeML/
├── src/forgeml/
│   ├── cli/                  # Typer CLI commands (thin layer)
│   │   ├── app.py            #   Main app and subcommand registration
│   │   ├── train.py          #   forge train (thin dispatcher)
│   │   ├── train_llm.py      #   forge train llm
│   │   ├── train_vision.py   #   forge train vision
│   │   ├── train_audio.py    #   forge train audio
│   │   ├── train_multimodal.py #  forge train multimodal
│   │   ├── train_ml.py       #   forge train ml
│   │   ├── predict.py        #   forge predict (thin dispatcher)
│   │   ├── predict_llm.py    #   forge predict llm
│   │   ├── predict_vision.py #   forge predict vision
│   │   ├── predict_audio.py  #   forge predict audio
│   │   ├── predict_multimodal.py # forge predict multimodal
│   │   ├── predict_ml.py     #   forge predict ml
│   │   ├── data.py           #   forge data prepare/augment/version/validate
│   │   ├── eval.py           #   forge eval llm/audio/ml/gguf-*
│   │   ├── publish.py        #   forge publish hf/modelcard
│   │   ├── convert.py        #   forge convert gguf/quantize/onnx/coreml/tflite/merge-lora
│   │   ├── serve.py          #   forge serve llamacpp/ollama/vllm/gradio
│   │   ├── plugin.py         #   forge plugin list/activate/deactivate/install/init
│   │   ├── chat.py           #   forge chat
│   │   ├── init_cmd.py       #   forge init
│   │   ├── tensorboard.py    #   forge tensorboard
│   │   └── hardware.py       #   forge hardware
│   ├── config/               # Pydantic v2 config models and YAML loader
│   ├── tasks/                # Task type system and registry
│   ├── backends/             # Training backends (auto-discovered via pkgutil)
│   ├── data/                 # Data loading and processing
│   ├── evaluation/           # Model evaluation
│   ├── publishing/           # HuggingFace Hub upload and model cards
│   ├── export/               # ONNX, CoreML, TFLite export
│   ├── serving/              # vLLM, Gradio serving backends
│   ├── llamacpp/             # llama.cpp binary manager, GGUF conversion
│   ├── hardware/             # GPU/CPU/RAM detection
│   ├── monitoring/           # TensorBoard callbacks
│   ├── pipeline/             # DAG pipeline engine
│   ├── search/               # Optuna hyperparameter search
│   ├── plugins.py            # Plugin system
│   └── utils/                # Lazy imports, subprocess, path helpers
├── configs/
│   ├── templates/            # Template YAML configs (25 templates)
│   └── samples/              # Sample configs
├── tests/                    # Unit and integration tests
├── docs/                     # MkDocs documentation
├── mkdocs.yml                # MkDocs Material configuration
└── pyproject.toml            # Package configuration
```

## Git Workflow

1. **Create a feature branch from `dev`**:
   ```bash
   git checkout dev
   git pull origin dev
   git checkout -b feature/my-feature
   ```

2. **Make your changes** and ensure all checks pass:
   ```bash
   pytest tests/ -v
   ruff check src/forgeml/
   mypy src/
   ```

3. **Commit with conventional commit messages**:
   ```bash
   git commit -m "feat: add support for new training backend"
   ```

4. **Submit a pull request to the `dev` branch** (not `main`).

!!! note
    The `main` branch is reserved for stable releases. All development work targets `dev`.

## Code Conventions

- **Type hints** on all public functions
- **PEP 8** via ruff (line-length=100, target Python 3.10)
- **Pydantic v2** for configuration objects, dataclasses for simple data
- **Thin CLI layer** -- business logic goes in library modules, not in CLI commands
- **`yaml.safe_load()`** exclusively -- never `yaml.load()`
- **Never `shell=True`** in subprocess calls -- use argument lists
- **Lazy imports** for heavy dependencies (torch, transformers, trl, unsloth, etc.)
- **Backends self-register** via `register_backend()` at module level; auto-discovered via pkgutil
- **Backends declare `extra_name` and `priority`** as `ClassVar` attributes
- **Plugins** use `importlib.metadata.entry_points(group="forgeml.backends")` with explicit activation

## Adding a New Backend

1. Create a new file in `src/forgeml/backends/`
2. Subclass the appropriate base class (`BaseBackend`, `LLMBackend`, `VisionBackend`, etc.)
3. Declare `extra_name` and `priority` as `ClassVar` attributes
4. Call `register_backend()` at module level
5. Add any new dependencies to the appropriate extras group in `pyproject.toml`

## Adding a New Task Type

1. Create a `TaskInfo` in `src/forgeml/tasks/`
2. Register it in the task registry
3. Add a template config in `configs/templates/`

## Questions?

Open an issue at [github.com/DiceSoft/ForgeML/issues](https://github.com/DiceSoft/ForgeML/issues).
