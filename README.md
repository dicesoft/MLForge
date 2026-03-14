<p align="center">
  <img src="docs/assets/images/forgeml-logo.svg" alt="ForgeML" width="320">
</p>

<p align="center">

![Status](https://img.shields.io/badge/status-pre--release-orange)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Code style](https://img.shields.io/badge/code%20style-ruff-orange)

</p>

**Universal CLI toolkit for ML model training and LLM fine-tuning.**

Train, fine-tune, evaluate, convert, and serve ML models across five modalities — all from one CLI.

<p align="center">
  <img src="docs/assets/images/forge-init.gif" alt="ForgeML init wizard showing interactive template selection across 5 modalities (text, vision, audio, tabular, multimodal) with automatic config generation" width="800">
</p>

<details>
<summary>Init wizard description</summary>

The `forge init` wizard walks through an interactive template selection: first choosing a modality (text, vision, audio, tabular, multimodal), then picking a specific template (e.g., text/chat, vision/classification), selecting a base model, and finally generating a complete YAML config file with working defaults. The entire flow takes under 30 seconds and produces a ready-to-train project directory.

</details>

ForgeML takes you from zero to a deployed model in minutes. Initialize a project with an interactive wizard, train with optimized backends, convert and quantize for edge deployment, and serve with a single command. Everything is driven by reproducible YAML configs.

---

## Why ForgeML?

- **Five modalities, one tool** — Text/LLM, vision, audio, tabular, and multimodal training under a single CLI. No juggling separate frameworks.
- **Full lifecycle** — `forge init` to `forge serve` covers project setup, training, evaluation, export, and deployment.
- **Interactive TUI** — A guided init wizard, config editor, and live training dashboard powered by Rich and beaupy.
- **Zero-config start** — Every template generates a working config with real datasets. Run `forge init` then `forge train` immediately.
- **YAML-driven reproducibility** — Every training run is fully defined by a single config file. Share it, version it, reproduce it.

---

## Features

| Category | Key Features |
|----------|-------------|
| **Train** | LLM fine-tuning (SFT, QLoRA, DPO, PPO, KTO, ORPO, NER, summarization, translation, QA), vision, audio, multimodal, classical ML |
| **Evaluate** | lm-eval-harness benchmarks, GGUF perplexity, audio WER/CER, classical ML metrics |
| **Convert** | GGUF, ONNX, CoreML, TFLite + automatic LoRA merge |
| **Serve** | llama.cpp, Ollama, vLLM, Gradio auto-generated demos |
| **Data** | Augmentation (image/audio/text), DVC versioning, Cleanlab validation, 22 ready-to-use templates |
| **Automate** | DAG pipeline engine, Optuna hyperparameter search, plugin system |
| **Agent/CI** | `--json` structured output, `--non-interactive`, `--set` config overrides, `forge config schema`, `forge status` |

---

## Quick Start

### Prerequisites

- Python 3.10+
- Git
- GPU optional (NVIDIA CUDA recommended for LLM training)

Check your system with `forge hardware`:

<p align="center">
  <img src="docs/assets/images/forge-hardware.gif" alt="ForgeML hardware detection output showing GPU model and VRAM, CUDA version, CPU model and core count, total and available RAM, and training recommendations based on detected hardware" width="800">
</p>

<details>
<summary>Hardware detection description</summary>

The `forge hardware` command displays a Rich-formatted panel showing: GPU model name and VRAM (e.g., NVIDIA RTX 4090, 24 GB), CUDA version, CPU model and core count, total and available system RAM, and personalized training recommendations based on the detected hardware capabilities (e.g., suggested quantization levels, maximum model sizes).

</details>

### Install

```bash
git clone https://github.com/DiceSoft/ForgeML.git
cd ForgeML
pip install -e ".[all]"
```

### Your first model in 6 commands

```bash
forge init my-chatbot --template text/chat    # Create project with working config
cd my-chatbot
forge train llm --config forge.yaml           # Fine-tune the model
forge convert gguf --model ./output --auto-merge --install-llamacpp  # Convert to GGUF
forge convert quantize --input output/*.gguf --quant q4_k_m          # Quantize
forge serve llamacpp --model output/*-q4_k_m.gguf                    # Serve
forge chat --model output/*-q4_k_m.gguf       # Chat with your model
```

---

## Modality Showcase

### Text / LLM

```bash
forge init my-llm --template text/chat
forge train llm --config forge.yaml
forge chat --model output/*-q4_k_m.gguf
```

Supports SFT, QLoRA, DPO, PPO, KTO, ORPO, NER, summarization, translation, and QA. Backends: Unsloth, TRL, torchtune, Axolotl.

### Vision

```bash
forge init my-classifier --template vision/classification
forge train vision --config forge.yaml
forge predict vision ./test-images/ --model ./output
```

Image classification (HuggingFace/timm), object detection (YOLO), and image generation (Diffusers LoRA/DreamBooth).

### Audio

```bash
forge init my-asr --template audio/asr
forge train audio --config forge.yaml
forge predict audio recording.wav --model ./output
```

Whisper ASR fine-tuning and audio classification.

### Tabular

```bash
forge init my-model --template tabular/classification
forge train ml --config forge.yaml
forge predict ml data.csv --model ./output
```

sklearn, XGBoost, LightGBM, CatBoost, and Prophet time series — with automatic Optuna hyperparameter search.

### Multimodal

```bash
forge init my-vlm --template multimodal/vlm
forge train multimodal --config forge.yaml
forge predict multimodal image.jpg --model ./output --prompt "Describe this image"
```

LLaVA vision-language model fine-tuning with GGUF vision export.

---

## How It Works

ForgeML is config-first. A single YAML file defines your entire training run:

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

The config flows through Pydantic v2 validation, merges with task-type defaults, and feeds into the auto-selected backend. Override any field from the CLI with `--set`:

```bash
forge train llm --config forge.yaml --set training.epochs=1 --set dataset.max_samples=100 --yes
```

<p align="center">
  <img src="docs/assets/images/forge-train-summary.gif" alt="ForgeML training summary showing a Rich-formatted table with model name, dataset, task type, device (GPU/CPU), LoRA configuration, training hyperparameters, and output directory" width="800">
</p>

<details>
<summary>Training summary description</summary>

The training summary displays a Rich-formatted table before training begins, showing: the selected model (e.g., unsloth/llama-3-8b-bnb-4bit), dataset name and format, task type (text/chat), detected device (CUDA GPU or CPU), LoRA rank and target modules, training hyperparameters (epochs, batch size, learning rate, scheduler), and the output directory. This gives a complete at-a-glance overview of the training run configuration.

</details>

---

## Architecture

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

The CLI is a thin layer. Config loading, backend resolution, and all business logic live in library modules. Backends self-register via `register_backend()` and are auto-discovered at import time. Plugins extend the registry through standard Python entry points.

## Built With

<p align="center">
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>&nbsp;
  <a href="https://huggingface.co"><img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face"></a>&nbsp;
  <a href="https://scikit-learn.org"><img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"></a>&nbsp;
  <a href="https://ultralytics.com"><img src="https://img.shields.io/badge/Ultralytics-111F68?style=for-the-badge&logo=ultralytics&logoColor=white" alt="Ultralytics"></a>&nbsp;
  <a href="https://github.com/openai/whisper"><img src="https://img.shields.io/badge/Whisper-412991?style=for-the-badge&logo=openai&logoColor=white" alt="Whisper"></a>&nbsp;
  <a href="https://sbert.net"><img src="https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Sentence Transformers"></a>
  <br>
  <a href="https://onnx.ai"><img src="https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX"></a>&nbsp;
  <a href="https://www.tensorflow.org/lite"><img src="https://img.shields.io/badge/TFLite-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TFLite"></a>&nbsp;
  <a href="https://developer.apple.com/machine-learning/core-ml/"><img src="https://img.shields.io/badge/CoreML-000000?style=for-the-badge&logo=apple&logoColor=white" alt="CoreML"></a>&nbsp;
  <a href="https://www.gradio.app"><img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio"></a>&nbsp;
  <a href="https://ollama.com"><img src="https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white" alt="Ollama"></a>
  <br>
  <a href="https://docs.pydantic.dev"><img src="https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic"></a>&nbsp;
  <a href="https://dvc.org"><img src="https://img.shields.io/badge/DVC-13ADC7?style=for-the-badge&logo=dvc&logoColor=white" alt="DVC"></a>&nbsp;
  <a href="https://www.tensorflow.org/tensorboard"><img src="https://img.shields.io/badge/TensorBoard-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorBoard"></a>
</p>

---

## Installation

### From source

```bash
git clone https://github.com/DiceSoft/ForgeML.git
cd ForgeML
pip install -e ".[all]"        # Quick-start bundle (torch + trl + monitoring)
```

### Optional extras

Install only the backends you need:

| Extra | Use Case |
|-------|----------|
| `unsloth` | Fast GPU training (SFT/QLoRA) |
| `trl` | General LLM training (SFT/DPO/PPO/KTO/ORPO) |
| `torchtune` | Native PyTorch fine-tuning |
| `axolotl` | Multi-GPU training (DeepSpeed/FSDP) |
| `vision` | Image classification |
| `ultralytics` | Object detection (YOLO) |
| `diffusion` | Image generation (LoRA/DreamBooth) |
| `audio` | Speech recognition and audio classification |
| `ml` | Classical ML (sklearn, XGBoost, LightGBM) |
| `embeddings` | Sentence embedding training |
| `eval` | LLM benchmarks (lm-eval-harness) |
| `onnx` | ONNX export |
| `coreml` | CoreML export (macOS) |
| `tflite` | TFLite export (mobile) |
| `vllm` | High-throughput serving (Linux) |
| `gradio` | Auto-generated web demos |
| `all` | Quick-start bundle |

```bash
pip install -e ".[unsloth]"    # Example: install with Unsloth backend
pip install -e ".[vision,ml]"  # Example: vision + classical ML
```

See the [full extras list](https://github.com/DiceSoft/ForgeML/blob/main/pyproject.toml) in `pyproject.toml`.

---

## Agent & CI Integration

ForgeML is fully usable by AI agents (Claude Code, Cursor, Aider) and CI/CD pipelines:

```bash
# Structured JSON output on any command
forge --json train llm --config forge.yaml --yes
forge --json eval llm --model ./output --tasks arc_challenge
forge --json hardware

# Non-interactive mode (auto-enabled when CI=true)
forge --non-interactive init my-project --template text/chat

# Config overrides without file editing
forge train llm --config forge.yaml --set training.epochs=1 --set dataset.max_samples=100 --yes

# Validate configs and export schema
forge config validate forge.yaml
forge config schema --section model

# Project health check
forge status
```

Every training run writes a machine-readable `train_result.json` to the output directory. Use `--run-id` for deterministic run naming.

---

## Notebooks

Interactive Jupyter notebooks to get hands-on with each modality:

| Notebook | Description |
|----------|-------------|
| [Quick Start: LLM Fine-Tuning](notebooks/01-quickstart-llm-finetune.ipynb) | Fine-tune TinyLlama with LoRA on the Alpaca dataset |
| [Classical ML Classification](notebooks/02-tabular-ml-classification.ipynb) | Train and evaluate XGBoost/sklearn classifiers |
| [Vision Classification](notebooks/03-vision-image-classification.ipynb) | Image classification with ViT and streaming datasets |
| [Pipeline Automation](notebooks/04-pipeline-automation.ipynb) | Multi-step DAG workflows with dependencies |
| [Configuration Mastery](notebooks/05-config-deep-dive.ipynb) | Templates, validation, and tuning best practices |

> All notebooks use small models and limited samples — runnable on consumer hardware in minutes.

---

## Links

- [Documentation](https://dicesoft.github.io/ForgeML/) — Full guides, CLI reference, and API docs
- [Contributing](CONTRIBUTING.md) — Development setup and contribution guidelines
- [Changelog](CHANGELOG.md)
- [License](LICENSE) — MIT

---

*ForgeML is pre-release software. APIs may change between versions.*
