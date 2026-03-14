---
hide:
  - navigation
  - toc
---

<div style="text-align: center; padding: 2rem 0;" markdown>

# ForgeML

**Universal CLI toolkit for ML model training, fine-tuning, evaluation, and deployment.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/DiceSoft/ForgeML/blob/main/LICENSE)
[![Status](https://img.shields.io/badge/status-pre--release-orange)](https://github.com/DiceSoft/ForgeML)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

</div>

## Install

```bash
git clone https://github.com/DiceSoft/ForgeML.git
cd ForgeML
pip install -e ".[all]"
```

<div class="grid cards" markdown>

-   :material-brain: **Train**

    ---

    Fine-tune LLMs, vision models, audio models, multimodal (VLM), and classical ML — with Unsloth, TRL, torchtune, Axolotl, Ultralytics, and more.

-   :material-chart-box: **Evaluate**

    ---

    Benchmarks via lm-eval-harness, GGUF perplexity, audio WER/CER, and sklearn metrics — all from the CLI.

-   :material-swap-horizontal: **Convert & Export**

    ---

    Export to GGUF, ONNX, CoreML, and TFLite for edge and mobile deployment.

-   :material-server: **Serve**

    ---

    Deploy models with llama.cpp, Ollama, vLLM, or generate a Gradio demo in one command.

-   :material-database: **Data Tools**

    ---

    Augmentation (text, image, audio), validation with Cleanlab, and versioning with DVC.

-   :material-cog: **Automate**

    ---

    DAG-based pipelines, Optuna hyperparameter search, and a plugin system for custom backends.

</div>

## Quick Start

```bash
# Initialize a project with an interactive wizard
forge init my-project
cd my-project

# Train a model
forge train llm --config forge.yaml

# Convert to GGUF for local inference
forge convert gguf --model ./output

# Chat with your model
forge chat --model output.gguf
```

## Modality Showcase

=== "Text / LLM"

    ```yaml
    task: text-chat
    base_model: unsloth/Llama-3.2-1B-Instruct
    dataset:
      path: my_data.jsonl
      format: chatml
    training:
      epochs: 3
      batch_size: 4
      learning_rate: 2e-4
      quantization: q4
    ```

    ```bash
    forge train llm --config forge.yaml
    ```

=== "Vision"

    ```yaml
    task: image-classification
    base_model: google/vit-base-patch16-224
    dataset:
      path: ./images/
      format: image-folder
    training:
      epochs: 10
      batch_size: 16
    ```

    ```bash
    forge train vision --config forge.yaml
    ```

=== "Audio"

    ```yaml
    task: speech-recognition
    base_model: openai/whisper-small
    dataset:
      path: ./audio_data/
      format: audio-folder
    training:
      epochs: 5
      batch_size: 8
    ```

    ```bash
    forge train audio --config forge.yaml
    ```

=== "Classical ML"

    ```yaml
    task: tabular-classification
    base_model: xgboost
    dataset:
      path: data.csv
      format: csv
      target_column: label
    training:
      n_estimators: 100
    ```

    ```bash
    forge train ml --config forge.yaml
    ```

=== "Multimodal"

    ```yaml
    task: visual-qa
    base_model: llava-hf/llava-1.5-7b-hf
    dataset:
      path: ./vqa_data/
      format: llava
    training:
      epochs: 3
      batch_size: 2
    ```

    ```bash
    forge train multimodal --config forge.yaml
    ```

<div style="text-align: center; padding: 2rem 0;" markdown>

[Get Started :material-arrow-right:](getting-started.md){ .md-button .md-button--primary }
[CLI Reference](cli-reference.md){ .md-button }

</div>
