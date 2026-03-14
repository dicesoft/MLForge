# CLI Reference

Complete reference for all ForgeML CLI commands.

## Global Options

```bash
forge [OPTIONS] COMMAND [ARGS]...

Options:
  -V, --version        Show version and exit
  -v, --verbose        Increase verbosity (-v, -vv)
  --quiet              Suppress all output except errors
  --no-color           Disable color output
  --json               Output results as JSON (machine-readable)
  --non-interactive    Disable all interactive prompts (implies --yes)
  --batch              Alias for --non-interactive
```

!!! tip "Agent & CI Usage"
    Use `--json` for structured output parseable by AI agents and scripts.
    Use `--non-interactive` (or set `CI=true`) to prevent blocking prompts.
    When `--json` is active, errors are emitted as JSON to stderr and Rich formatting is suppressed.

## Command Overview

| Command | Description | Maturity |
|---------|-------------|----------|
| `forge init` | Scaffold a new project with config template | :material-check-circle: Stable |
| `forge train llm` | Train/fine-tune an LLM | :material-check-circle: Stable |
| `forge train vision` | Train a vision model | :material-flask-outline: Beta |
| `forge train audio` | Train an audio model | :material-flask-outline: Beta |
| `forge train multimodal` | Train a multimodal VLM | :material-test-tube: Experimental |
| `forge train ml` | Train a classical ML model | :material-flask-outline: Beta |
| `forge data prepare` | Download and validate dataset | :material-check-circle: Stable |
| `forge data augment` | Apply data augmentation | :material-flask-outline: Beta |
| `forge data version` | DVC data versioning | :material-flask-outline: Beta |
| `forge data validate` | Cleanlab data quality validation | :material-flask-outline: Beta |
| `forge run` | Run a multi-step pipeline | :material-flask-outline: Beta |
| `forge eval llm` | Evaluate with lm-eval-harness | :material-flask-outline: Beta |
| `forge eval audio` | Evaluate audio model (WER/CER) | :material-flask-outline: Beta |
| `forge eval ml` | Evaluate ML model | :material-flask-outline: Beta |
| `forge eval gguf-perplexity` | Measure GGUF perplexity | :material-check-circle: Stable |
| `forge eval gguf-compare` | Compare GGUF models | :material-check-circle: Stable |
| `forge eval gguf-benchmark` | Run llama-bench benchmarks | :material-check-circle: Stable |
| `forge predict vision` | Run vision inference | :material-flask-outline: Beta |
| `forge predict llm` | Run LLM text generation | :material-check-circle: Stable |
| `forge predict ml` | Run classical ML inference | :material-flask-outline: Beta |
| `forge predict audio` | Run audio inference | :material-flask-outline: Beta |
| `forge predict multimodal` | Run VLM inference | :material-test-tube: Experimental |
| `forge publish hf` | Publish to HuggingFace Hub | :material-flask-outline: Beta |
| `forge publish modelcard` | Generate a model card | :material-flask-outline: Beta |
| `forge convert gguf` | Convert to GGUF format | :material-check-circle: Stable |
| `forge convert merge-lora` | Merge LoRA adapter | :material-check-circle: Stable |
| `forge convert quantize` | Quantize a GGUF model | :material-check-circle: Stable |
| `forge convert onnx` | Convert to ONNX format | :material-flask-outline: Beta |
| `forge convert coreml` | Convert to CoreML (macOS only) | :material-test-tube: Experimental |
| `forge convert tflite` | Convert to TFLite | :material-test-tube: Experimental |
| `forge convert gguf-vision` | Convert VLM to GGUF | :material-test-tube: Experimental |
| `forge serve llamacpp` | Serve via llama.cpp | :material-check-circle: Stable |
| `forge serve ollama` | Create Ollama model | :material-check-circle: Stable |
| `forge serve vllm` | Serve via vLLM (Linux only) | :material-test-tube: Experimental |
| `forge serve gradio` | Launch Gradio demo | :material-test-tube: Experimental |
| `forge plugin list` | List plugins | :material-test-tube: Experimental |
| `forge plugin activate` | Activate a plugin | :material-test-tube: Experimental |
| `forge plugin deactivate` | Deactivate a plugin | :material-test-tube: Experimental |
| `forge chat` | Interactive chat | :material-check-circle: Stable |
| `forge tensorboard` | Launch TensorBoard | :material-check-circle: Stable |
| `forge hardware` | Detect GPU/CPU/RAM | :material-check-circle: Stable |
| `forge status` | Project health check (config, last run, GPU) | :material-flask-outline: Beta |
| `forge config schema` | Export JSON Schema for config validation | :material-flask-outline: Beta |
| `forge config validate` | Validate a config file without training | :material-flask-outline: Beta |

!!! info "Maturity Levels"
    - :material-check-circle: **Stable** -- Core functionality, well-tested, unlikely to change
    - :material-flask-outline: **Beta** -- Functional and usable, API may evolve
    - :material-test-tube: **Experimental** -- New, may have rough edges or platform restrictions

---

## Project Setup

### `forge init`

Initialize a new ForgeML project.

```bash
forge init PROJECT_NAME [OPTIONS]

Arguments:
  PROJECT_NAME  Name of the project directory to create

Options:
  -t, --template TEXT    Config template (text/chat, text/instruction, text/dpo,
                         text/kto, text/orpo, text/rlhf, text/code, text/completion,
                         text/embedding, text/ner, text/summarization,
                         text/translation, text/qa, vision/classification,
                         vision/object_detection, vision/generation, audio/asr,
                         audio/classification, multimodal/vlm,
                         tabular/classification, tabular/regression,
                         tabular/timeseries) or sample name
  --no-interactive       Skip prompts

Examples:
  forge init my-project --template text/chat
  forge init my-project --template vision/classification
  forge init my-project --template tinyllama-alpaca --no-interactive
```

---

## Training

### `forge train llm`

Train an LLM using the specified configuration. Supports SFT, QLoRA, DPO, PPO (RLHF), KTO, ORPO, code fine-tuning, and embedding training.

```bash
forge train llm [OPTIONS]

Options:
  -c, --config PATH     Path to training config YAML (default: forge.yaml).
                         Use '-' to read from stdin.
  -y, --yes             Skip confirmation prompt
  -q, --quiet           Suppress non-essential warnings
  -l, --log-file PATH   Path to save training logs as JSONL
  -t, --tensorboard-auto  Auto-launch TensorBoard in browser
  -s, --set TEXT        Override config values (repeatable).
                         Format: section.key=value
  --run-id TEXT         Deterministic run identifier (alphanumeric + hyphens, max 64 chars)

Examples:
  forge train llm --config forge.yaml
  forge train llm --config my-config.yaml --yes --quiet
  forge train llm --config forge.yaml --set training.epochs=1 --set dataset.max_samples=100 --yes
  forge train llm --config forge.yaml --run-id experiment-001
  forge --json train llm --config forge.yaml --yes  # JSON output
```

### `forge train vision`

Train a vision model using the specified configuration.

```bash
forge train vision [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)
  -y, --yes          Skip confirmation prompt
  -q, --quiet        Suppress non-essential warnings
  -l, --log-file PATH  Path to save training logs as JSONL
  -t, --tensorboard-auto  Auto-launch TensorBoard in browser
  --temp-data        Extract HF datasets to temp directory (cleaned up after training)

Supported task types:
  vision/classification    Image classification (HuggingFace/timm models)
  vision/object_detection  Object detection (Ultralytics/YOLO)
  vision/generation        Image generation (Diffusers LoRA/DreamBooth)

Examples:
  forge train vision --config forge.yaml
  forge train vision --config vit-imagenet.yaml --yes --quiet
  forge train vision --config forge.yaml --tensorboard-auto
```

### `forge train audio`

Train an audio model (ASR, classification).

```bash
forge train audio [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)
  -y, --yes          Skip confirmation prompt
  -q, --quiet        Suppress non-essential warnings
  -l, --log-file PATH  Path to save training logs as JSONL
  -t, --tensorboard-auto  Auto-launch TensorBoard in browser

Supported task types:
  audio/asr              Whisper automatic speech recognition
  audio/classification   Audio classification (HuggingFace)

Examples:
  forge train audio --config forge.yaml
```

### `forge train multimodal`

Train a multimodal VLM (LLaVA).

```bash
forge train multimodal [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)
  -y, --yes          Skip confirmation prompt
  -q, --quiet        Suppress non-essential warnings
  -l, --log-file PATH  Path to save training logs as JSONL
  -t, --tensorboard-auto  Auto-launch TensorBoard in browser

Supported task types:
  multimodal/vlm    Vision-language model fine-tuning (LLaVA)

Examples:
  forge train multimodal --config forge.yaml
```

### `forge train ml`

Train a classical ML model (sklearn, XGBoost, LightGBM, CatBoost, Prophet).

```bash
forge train ml [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)
  -y, --yes          Skip confirmation prompt
  -q, --quiet        Suppress non-essential warnings

Supported task types:
  tabular/classification  Tabular classification
  tabular/regression      Tabular regression
  tabular/timeseries      Time series forecasting (Prophet)

Examples:
  forge train ml --config forge.yaml
```

---

## Data Management

### `forge data prepare`

Download and validate a dataset without starting training.

```bash
forge data prepare [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)
  -y, --yes          Skip confirmation prompts for large downloads
  -q, --quiet        Suppress progress output

Examples:
  forge data prepare --config forge.yaml
  forge data prepare --config forge.yaml --yes
```

### `forge data augment`

Apply data augmentation (image, audio, text).

```bash
forge data augment [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)

Examples:
  forge data augment --config forge.yaml
```

### `forge data version`

Create a DVC data version snapshot.

```bash
forge data version [OPTIONS] MESSAGE

Arguments:
  MESSAGE  Commit message for the snapshot

Examples:
  forge data version "snapshot v1"
```

### `forge data validate`

Run Cleanlab data quality validation.

```bash
forge data validate [OPTIONS]

Options:
  -c, --config PATH  Path to training config YAML (default: forge.yaml)

Examples:
  forge data validate --config forge.yaml
```

---

## Evaluation

### `forge eval llm`

Evaluate a HuggingFace model using lm-eval-harness benchmarks.

```bash
forge eval llm [OPTIONS]

Options:
  -m, --model PATH      Path to HuggingFace model directory or model name
                         (required for eval, optional with --list-tasks)
  -t, --tasks TEXT      Comma-separated benchmark tasks
                         (e.g. arc_challenge,hellaswag) [required]
  -n, --num-fewshot INT Number of few-shot examples (default: 0)
  -b, --batch-size TEXT Batch size for evaluation (integer or 'auto', default: 1)
  -l, --limit INT       Max samples per task (useful for quick testing)
  --list-tasks          List available lm-eval benchmark tasks and exit

Examples:
  forge eval llm --model ./output --tasks arc_challenge,hellaswag
  forge eval llm --model ./output --tasks arc_challenge --num-fewshot 5 --limit 100
  forge eval llm --list-tasks
```

### `forge eval audio`

Evaluate an audio model (WER/CER metrics).

```bash
forge eval audio [OPTIONS]

Options:
  -m, --model PATH  Path to trained audio model directory [required]

Examples:
  forge eval audio --model ./output
```

### `forge eval ml`

Evaluate a classical ML model (accuracy, F1, RMSE, etc.).

```bash
forge eval ml [OPTIONS]

Options:
  -m, --model PATH  Path to trained ML model directory [required]

Examples:
  forge eval ml --model ./output
```

### `forge eval gguf-perplexity`

Measure perplexity of a GGUF model using llama-perplexity.

```bash
forge eval gguf-perplexity [OPTIONS]

Options:
  -m, --model PATH        Path to GGUF model file [required]
  -d, --dataset PATH      Path to text file for perplexity evaluation
  -c, --context-size INT  Context window size (default: 512)

Examples:
  forge eval gguf-perplexity --model model.gguf
  forge eval gguf-perplexity --model model.gguf --dataset test.txt --context-size 1024
```

### `forge eval gguf-compare`

Compare perplexity across multiple GGUF model files.

```bash
forge eval gguf-compare [OPTIONS]

Options:
  -m, --models PATH       Paths to GGUF model files (specify multiple times) [required]
  -d, --dataset PATH      Path to text file for perplexity evaluation
  -c, --context-size INT  Context window size (default: 512)

Examples:
  forge eval gguf-compare --models model-q4.gguf --models model-q8.gguf
  forge eval gguf-compare --models a.gguf --models b.gguf --models c.gguf --dataset test.txt
```

### `forge eval gguf-benchmark`

Run llama-bench performance benchmarks on a GGUF model.

```bash
forge eval gguf-benchmark [OPTIONS]

Options:
  -m, --model PATH  Path to GGUF model file [required]

Examples:
  forge eval gguf-benchmark --model model.gguf
```

---

## Inference

### `forge predict llm`

Run LLM text generation inference.

```bash
forge predict llm [OPTIONS]

Options:
  --prompt TEXT     Text prompt for generation [required]
  -m, --model PATH Path to trained model directory [required]
  -o, --output PATH Save result to file

Examples:
  forge predict llm --prompt "Hello" --model ./output
  forge predict llm --prompt "Hello" --model ./output -o result.json
```

### `forge predict vision`

Run vision model inference on images.

```bash
forge predict vision INPUT_PATH [OPTIONS]

Arguments:
  INPUT_PATH  Path to an image file or directory of images

Options:
  -m, --model PATH   Path to trained model directory (with config.json)
  -k, --top-k INT    Number of top predictions to show (default: 5)
  -f, --format TEXT   Output format: table, json, or csv (default: table)
  -o, --output PATH  Save results to file (.json, .jsonl, .csv, .txt)
  -c, --config PATH  Path to forge config YAML to auto-detect model from output.dir

Examples:
  forge predict vision photo.jpg --model ./output
  forge predict vision ./test-images/ --model ./output --top-k 3
  forge predict vision photo.jpg --config forge.yaml --format json
  forge predict vision photo.jpg --model ./output -o results.csv
```

### `forge predict audio`

Transcribe or classify audio.

```bash
forge predict audio INPUT_PATH [OPTIONS]

Arguments:
  INPUT_PATH  Path to an audio file

Options:
  -m, --model PATH  Path to trained audio model directory [required]

Examples:
  forge predict audio recording.wav --model ./output
```

### `forge predict multimodal`

Run VLM inference on an image with a text prompt.

```bash
forge predict multimodal INPUT_PATH [OPTIONS]

Arguments:
  INPUT_PATH  Path to an image file

Options:
  --prompt TEXT     Text prompt [required]
  -m, --model PATH Path to trained model directory [required]

Examples:
  forge predict multimodal image.jpg --prompt "Describe this image" --model ./output
```

### `forge predict ml`

Run classical ML inference on tabular data.

```bash
forge predict ml INPUT_PATH [OPTIONS]

Arguments:
  INPUT_PATH  Path to CSV data file

Options:
  -m, --model PATH  Path to trained ML model directory [required]
  -o, --output PATH Save predictions to file

Examples:
  forge predict ml data.csv --model ./output
  forge predict ml data.csv --model ./output -o predictions.csv
```

---

## Conversion & Export

### `forge convert gguf`

Convert a Hugging Face model to GGUF format. Supports auto-merging LoRA adapters.

```bash
forge convert gguf [OPTIONS]

Options:
  -m, --model PATH       Path to Hugging Face model directory [required]
  -o, --output PATH      Output path for GGUF file
  -t, --type [f16|bf16|f32|q8_0]  Output type (default: f16)
  --auto-merge           Auto-merge LoRA adapter before conversion
  --keep-merged          Keep the merged model directory after conversion
  --install-llamacpp     Download llama.cpp binaries if not installed

Examples:
  forge convert gguf --model ./output --type f16
  forge convert gguf --model ./output -o model.gguf --type q8_0
  forge convert gguf --model ./lora-adapter --auto-merge
```

### `forge convert merge-lora`

Merge a LoRA adapter with its base model into a standalone model.

```bash
forge convert merge-lora [OPTIONS]

Options:
  -a, --adapter PATH     Path to LoRA adapter directory [required]
  -o, --output PATH      Output path for merged model
  --dtype TEXT            Torch dtype (float16, bfloat16, float32)

Examples:
  forge convert merge-lora --adapter ./lora-output
  forge convert merge-lora -a ./adapter -o ./merged --dtype bfloat16
```

### `forge convert quantize`

Quantize a GGUF file to a smaller quantization type.

```bash
forge convert quantize [OPTIONS]

Options:
  -i, --input PATH   Path to input GGUF file [required]
  -o, --output PATH  Output path for quantized file
  -q, --quant TYPE   Quantization type [required]
  --install-llamacpp Download llama.cpp binaries if not installed

Quantization Types:
  q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k_s, q3_k_m, q3_k_l,
  q4_k_s, q4_k_m, q5_k_s, q5_k_m, q6_k, q8_k, f16, bf16, f32

Examples:
  forge convert quantize --input model.gguf --quant q4_k_m
  forge convert quantize -i model.gguf -q q5_k_m -o model-q5.gguf
```

### `forge convert onnx`

Convert a HuggingFace model to ONNX format.

```bash
forge convert onnx [OPTIONS]

Options:
  -m, --model PATH     Path to HuggingFace model directory [required]
  -o, --output PATH    Output directory for ONNX model

Examples:
  forge convert onnx --model ./output
  forge convert onnx --model ./output -o ./onnx-model
```

### `forge convert coreml`

Convert a HuggingFace model to Apple CoreML format.

!!! warning "Platform Requirement"
    CoreML export requires **macOS** with `coremltools` installed (`pip install -e ".[coreml]"`).

```bash
forge convert coreml [OPTIONS]

Options:
  -m, --model PATH     Path to HuggingFace model directory [required]
  -o, --output PATH    Output directory for CoreML model

Examples:
  forge convert coreml --model ./output
```

### `forge convert tflite`

Convert a model to TensorFlow Lite format (via PyTorch -> ONNX -> TFLite pipeline).

```bash
forge convert tflite [OPTIONS]

Options:
  -m, --model PATH     Path to model directory [required]
  -o, --output PATH    Output directory for TFLite model

Examples:
  forge convert tflite --model ./output
```

### `forge convert gguf-vision`

Convert a VLM to GGUF format (produces both model and mmproj files).

```bash
forge convert gguf-vision [OPTIONS]

Options:
  -m, --model PATH  Path to VLM model directory [required]

Examples:
  forge convert gguf-vision --model ./output
```

---

## Serving

### `forge serve llamacpp`

Start a llama.cpp inference server with OpenAI-compatible API.

```bash
forge serve llamacpp [OPTIONS]

Options:
  -m, --model PATH    Path to GGUF model file [required]
  -p, --port INTEGER  Server port (default: 8080)
  --ctx-size INTEGER  Context window size (default: 2048)
  -ngl, --gpu-layers INTEGER  GPU layers to offload (-1 for all, default: -1)

Examples:
  forge serve llamacpp --model model.gguf
  forge serve llamacpp -m model.gguf -p 8080 --ctx-size 4096
```

### `forge serve ollama`

Create an Ollama model from a GGUF file.

```bash
forge serve ollama [OPTIONS]

Options:
  -m, --model PATH       Path to GGUF model file [required]
  -n, --name TEXT        Name for the Ollama model [required]
  -t, --template TEXT    Chat template (chatml, llama, llama3, mistral)

Examples:
  forge serve ollama --model model.gguf --name my-model
  forge serve ollama -m model.gguf -n my-model -t chatml
```

### `forge serve vllm`

Serve a model via vLLM with high-throughput inference and OpenAI-compatible API.

!!! warning "Platform Requirement"
    vLLM requires **Linux** with NVIDIA GPU. Install with `pip install -e ".[vllm]"`.

```bash
forge serve vllm [OPTIONS]

Options:
  -m, --model PATH     Path to model directory or HuggingFace model ID [required]
  -p, --port INTEGER   Server port (default: 8000)

Examples:
  forge serve vllm --model ./output
```

### `forge serve gradio`

Launch a Gradio web demo for a model. Automatically generates an appropriate UI based on the task type.

```bash
forge serve gradio [OPTIONS]

Options:
  -m, --model PATH   Path to model directory [required]
  --task TEXT         Task type (e.g., text/chat, vision/classification)

Examples:
  forge serve gradio --model ./output --task text/chat
```

---

## Publishing

### `forge publish hf`

Publish a model to the HuggingFace Hub.

```bash
forge publish hf [OPTIONS]

Options:
  -m, --model PATH    Path to model directory to publish [required]
  -r, --repo-id TEXT  HuggingFace repo ID (e.g. username/model-name, auto-derived if omitted)
  --private           Create a private repository
  --message TEXT      Commit message for the upload (default: "Upload model via ForgeML")
  -y, --yes           Skip confirmation prompt

Examples:
  forge publish hf --model ./output
  forge publish hf --model ./output --repo-id myuser/my-model --private
```

### `forge publish modelcard`

Generate a standalone model card for a trained model.

```bash
forge publish modelcard [OPTIONS]

Options:
  -m, --model PATH  Path to model directory [required]

Examples:
  forge publish modelcard --model ./output
```

---

## Pipelines

### `forge run`

Run a multi-step pipeline defined in a YAML file. Supports DAG execution with topological sort, conditional steps, and resume from failure.

```bash
forge run PIPELINE_FILE [OPTIONS]

Arguments:
  PIPELINE_FILE  Path to pipeline YAML file

Options:
  --dry-run      Show execution plan without running

Examples:
  forge run pipeline.yaml
  forge run pipeline.yaml --dry-run
```

---

## Plugins

### `forge plugin list`

List installed and activated plugins.

### `forge plugin activate <name>`

Activate an installed plugin backend.

### `forge plugin deactivate <name>`

Deactivate a plugin.

### `forge plugin init <name>`

Generate a plugin project scaffold with the correct entry point structure.

---

## Chat

### `forge chat`

Start an interactive chat session with a model.

```bash
forge chat [OPTIONS]

Options:
  -m, --model PATH      Path to GGUF or Ollama model name [required]
  -s, --system TEXT     System prompt for the conversation
  -b, --backend [llamacpp|ollama]  Backend to use (auto-detected)

Interactive Commands:
  /exit, /quit          Exit the chat
  /clear                Clear conversation history
  /system <prompt>      Change system prompt

Examples:
  forge chat --model my-model.gguf
  forge chat -m my-ollama-model --backend ollama -s "You are a helpful assistant"
```

---

## Utilities

### `forge tensorboard`

Launch TensorBoard to visualise training logs.

```bash
forge tensorboard [OPTIONS]

Options:
  --log-dir PATH    Path to TensorBoard log directory (auto-detected from forge.yaml)
  -p, --port INT    Port for TensorBoard server (default: 6006)

Examples:
  forge tensorboard
  forge tensorboard --log-dir ./output/logs --port 6007
```

### `forge hardware`

Detect and display hardware information with training recommendations.

```bash
forge hardware [OPTIONS]

Options:
  --task [sft|dpo]  Show recommendations for task type

Examples:
  forge hardware
  forge --json hardware --task sft
```

---

## Configuration Management

### `forge config`

Launch the interactive TUI config editor (default behavior).

### `forge config schema`

Export the ForgeML config JSON Schema (Pydantic v2).

```bash
forge config schema [OPTIONS]

Options:
  -s, --section TEXT  Export schema for a specific section only
                      (task, model, training, dataset, lora, output, etc.)
  -o, --output PATH   Write schema to file

Examples:
  forge config schema                    # Full schema to stdout
  forge config schema --section model    # Model section only
  forge config schema -o schema.json     # Save to file
```

### `forge config validate`

Validate a config file against the schema without starting training.

```bash
forge config validate CONFIG_PATH

Arguments:
  CONFIG_PATH  Path to the YAML config file to validate

Examples:
  forge config validate forge.yaml
  forge --json config validate forge.yaml  # Structured error output
```

---

## Project Status

### `forge status`

Display project health: config validity, last training run, available models, GPU state.

```bash
forge status

Examples:
  forge status              # Rich panel output
  forge --json status       # JSON output for agents
```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Configuration error |
| 3 | Backend error |
| 4 | Network error |
| 5 | Hardware error |
| 6 | LLaMA.cpp error |
| 7 | Evaluation error |
| 8 | Publishing error |
| 10 | Audio error |
| 11 | Data pipeline error |
| 12 | Search error (Optuna) |
| 13 | Pipeline error |
| 14 | Serving error |
| 15 | Plugin error |
| 130 | Interrupted (Ctrl+C) |
