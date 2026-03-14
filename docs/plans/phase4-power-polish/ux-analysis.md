# Phase 4 UX Analysis — Power + Polish

## 1. Executive Summary

Phase 4 introduces significant surface area: 3 new serving backends, 2 new export formats, 2 new publishing workflows, 4 new text tasks, 3+ new training backends per modality, a plugin system, an interactive TUI, and a documentation site. This analysis examines how each addition fits the established ForgeML CLI grammar, config schema, and user mental model, and recommends concrete UX patterns for implementation.

**Key UX principles carried forward from Phases 1-3:**
- Commands follow `forge <verb> <noun> [--flags]` grammar
- Subcommands nest under Typer groups (`train`, `serve`, `convert`, `predict`, `eval`, `publish`, `data`, `run`)
- Config files use a flat YAML schema with modality-specific sections (`audio:`, `tabular:`, `multimodal:`)
- `backend: auto` is always the default, with explicit override
- Post-action "Next steps" blocks guide discoverability
- Error messages include actionable `pip install 'forgeml[extra]'` hints
- `forge init` scaffolds ready-to-run projects with interactive prompts

---

## 2. Current CLI Pattern Audit

ForgeML follows a consistent `forge <domain> <subcommand> --options` pattern:

- **Training**: `forge train {llm|vision|audio|multimodal|ml} --config forge.yaml`
- **Serving**: `forge serve {llamacpp|ollama} --model m.gguf`
- **Predict**: `forge predict {llm|vision|audio|multimodal|ml} --model m`
- **Convert**: `forge convert {gguf|onnx|quantize|gguf-vision} --model m`
- **Publish**: `forge publish hf --model m`
- **Eval**: `forge eval {llm|audio|ml|gguf-perplexity|gguf-compare|gguf-benchmark}`
- **Data**: `forge data {prepare|augment|version|validate}`
- **Pipeline**: `forge run pipeline.yaml`

All commands use `--config` or `--model` as the primary entry point. Error messages include actionable install hints (e.g., `pip install 'forgeml[audio]'`). The CLI is built with Typer + Rich, and templates exist for 18 config types across 5 modalities.

---

## 3. New CLI Commands — Design Recommendations

### 3.1 Serving Commands

**Current pattern** (from `src/forgeml/cli/serve.py`):
```
forge serve llamacpp --model m.gguf [--port 8080] [--ctx-size 2048] [--gpu-layers -1]
forge serve ollama   --model m.gguf --name model-name [--template chatml]
```

**Proposed Phase 4 commands:**

| Command | Pattern | Notes |
|---------|---------|-------|
| `forge serve vllm --model ./output -p 8000` | Matches existing serve pattern | Needs `--tensor-parallel`, `--max-model-len`, `--quantization` flags |
| `forge serve triton --model ./output --model-repo ./models` | Slightly different — Triton uses model repositories | Needs `--http-port`, `--grpc-port`, `--backend` flags |
| `forge serve gradio --model m --task text/chat` | New pattern — task-aware UI generation | Auto-detect task from model metadata |

**Concern**: `forge serve triton` breaks the `--model` convention because Triton uses model repositories, not single model files. Recommend:
- Accept `--model` as usual and auto-scaffold a Triton model repo structure from it
- Also accept `--model-repo` for users who already have a Triton repository layout

**vLLM command design:**
```
forge serve vllm --model ./output --port 8000 [--tensor-parallel 1] [--max-model-len 4096] [--quantization awq]
```

**Gradio command design:**
```
forge serve gradio --model ./output [--port 7860] [--share] [--task text/chat] [--title "My Model Demo"]
```

- `--task auto` reads `model_meta.json` or `config.json` from the model directory to determine modality
- If task cannot be auto-detected, require `--task text/chat` explicitly
- `--share` creates a public Gradio URL (useful for quick demos)
- The app launches in-process; `forge serve gradio` does NOT write files to disk

**Next-steps block for `forge serve vllm`:**
```
Next steps:
  curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "my-model", "messages": [{"role": "user", "content": "Hello!"}]}'

  Or use: forge chat --model my-model --backend vllm
```

**Next-steps block for `forge serve gradio`:**
```
Next steps:
  Open in browser: http://localhost:7860
  Share publicly:  forge serve gradio --model ./output --share
```

### 3.2 Conversion Commands

**Current pattern** (from `src/forgeml/cli/convert.py`):
```
forge convert gguf        --model ./output [--output m.gguf] [--type f16]
forge convert quantize    --input m.gguf --quant q4_k_m
forge convert gguf-vision --model ./output
forge convert onnx        --model ./output [--quantize]
```

**Proposed Phase 4 commands:**
```
forge convert coreml  --model ./output [--output m.mlpackage] [--precision float16|float32]
forge convert tflite  --model ./output [--output m.tflite] [--quantize] [--delegate gpu|nnapi|coreml]
```

These fit naturally into the existing pattern:
- `--model/-m` is required, `--output/-o` defaults to `<model>.<ext>`
- `--precision` for CoreML mirrors `--type` in GGUF conversion
- `--delegate` for TFLite is platform-specific; display a warning when the selected delegate is unavailable on the current OS
- `--quantize/-q` boolean flag mirrors ONNX command for consistency

**Platform-specific error pattern:**
```
x CoreML export is only supported on macOS. Use ONNX instead: forge convert onnx --model ./output
```

### 3.3 Publishing Commands

**Current pattern** (from `src/forgeml/cli/publish.py`):
```
forge publish hf --model ./output [--repo-id user/model] [--private] [--yes]
```

**Proposed Phase 4 commands:**
```
forge publish docker    --model ./output --name my-model [--tag latest] [--registry ghcr.io/user] [--push] [--base-image python:3.11-slim]
forge publish modelcard --model ./output [--output MODEL_CARD.md] [--template auto]
```

**Design rationale:**
- `forge publish docker` builds a Docker/OCI image containing the model + a minimal inference server. It follows the confirm-before-action pattern (`--yes/-y` to skip)
- `forge publish modelcard` generates a model card from training metadata (task type, metrics, dataset info, hardware used). The `--template auto` flag selects an appropriate template based on modality
- Both use `--model/-m` consistently

**Docker build output:**
```
i Building Docker image: my-model:latest
i Base image: python:3.11-slim
i Including: model weights, inference server, dependencies

Next steps:
  Run locally:  docker run -p 8000:8000 my-model:latest
  Push to registry: forge publish docker --model ./output --name my-model --push
```

### 3.4 New Training Backends

New backends should be transparent to the user — the `--backend` flag already supports swappable backends:

```bash
forge train llm --config f.yaml --backend axolotl
forge train llm --config f.yaml --backend torchtune
forge train llm --config f.yaml --backend llama-factory
forge train audio --config f.yaml --backend speechbrain
forge train audio --config f.yaml --backend audiocraft
forge train multimodal --config f.yaml --backend internvl
forge train multimodal --config f.yaml --backend qwen-vl
forge train multimodal --config f.yaml --backend florence
```

No new commands needed — just new `--backend` values. The auto-selection in `registry.get_for_task()` should update `_MODALITY_PRIORITY` to include new backends.

**Backend registration** (extends `src/forgeml/backends/registry.py`):
```python
_BACKEND_EXTRA_MAP: dict[str, str] = {
    # ... existing entries ...
    "axolotl": "axolotl",
    "torchtune": "torchtune",
    "llama-factory": "llama-factory",
    "speechbrain": "speechbrain",
    "audiocraft": "audiocraft",
    "internvl": "internvl",
    "qwen-vl": "qwen-vl",
    "florence": "florence",
}

_MODALITY_PRIORITY: dict[str, list[str]] = {
    "text": ["unsloth", "trl", "axolotl", "torchtune", "llama-factory", ...],
    "audio": ["whisper", "audio-classification", "speechbrain", "audiocraft"],
    "multimodal": ["llava", "internvl", "qwen-vl", "florence"],
    # tabular and vision unchanged
}
```

---

## 4. New Task Types — NER, Summarization, Translation, QA

### 4.1 Task Registration

These are `text/*` subtasks and fit the existing pattern in `src/forgeml/tasks/text.py`:

| Task | Type String | Default Backend | Dataset Formats |
|------|------------|-----------------|-----------------|
| NER | `text/ner` | `trl` | `conll`, `spacy`, `bio` |
| Summarization | `text/summarization` | `trl` | `article_summary`, `cnn_dailymail` |
| Translation | `text/translation` | `trl` | `parallel_corpus`, `opus` |
| QA | `text/qa` | `trl` | `squad`, `extractive_qa`, `generative_qa` |

### 4.2 Config Schema

NER and seq2seq tasks differ from causal LM fine-tuning. Key considerations:

```yaml
# text/ner example
task:
  type: text/ner

model:
  name: bert-base-cased
  num_labels: 9  # Already supported via ModelConfig.num_labels

dataset:
  name: conll2003
  format: ner_tags
  columns:
    tokens: tokens
    tags: ner_tags
```

```yaml
# text/summarization example
task:
  type: text/summarization

model:
  name: facebook/bart-large-cnn

dataset:
  name: cnn_dailymail
  format: summarization
  columns:
    source: article
    target: highlights
```

**Optional field additions to `TrainingConfig`:**
```python
max_target_length: int | None = None  # For seq2seq tasks (summarization, translation)
```

### 4.3 Config Templates Needed

New files in `configs/templates/`:
- `text-ner.yaml`
- `text-summarization.yaml`
- `text-translation.yaml`
- `text-qa.yaml`

### 4.4 Init Template Updates

Add to `VALID_TEMPLATES` in `src/forgeml/cli/init_cmd.py`:

```python
"text/ner",
"text/summarization",
"text/translation",
"text/qa",
```

**Interactive menu addition** (inserted after "Embeddings" section):
```
--- Text NLP Tasks ---
text/ner            -- Named entity recognition (BERT, RoBERTa)
text/summarization  -- Text summarization (BART, T5)
text/translation    -- Machine translation (mBART, NLLB)
text/qa             -- Question answering (BERT, RoBERTa)
```

**Template file mapping** (add to `_TEMPLATE_FILE_MAP`):
```python
"text/ner": "text-ner",
"text/summarization": "text-summarization",
"text/translation": "text-translation",
"text/qa": "text-qa",
```

**Default models** (add to `_prompt_model_name`):
```python
"text/ner": "bert-base-cased",
"text/summarization": "facebook/bart-large-cnn",
"text/translation": "facebook/nllb-200-distilled-600M",
"text/qa": "deepset/roberta-base-squad2",
```

**Default datasets**:
```python
"text/ner": "conll2003",
"text/summarization": "cnn_dailymail",
"text/translation": "wmt16",
"text/qa": "squad",
```

### 4.5 Evaluation Commands

- `forge eval ner --model ./output --dataset conll2003` (F1, precision, recall per entity)
- `forge eval summarization --model ./output --dataset cnn_dailymail --metric rouge` (ROUGE-1/2/L)

These follow the existing `forge eval <modality>` pattern.

---

## 5. Interactive TUI Mode (Textual)

### 5.1 TUI vs CLI: When to Use Each

The TUI should augment, not replace, the CLI. Recommended entry point:

```bash
forge tui              # Launch the full TUI
forge tui --project .  # Launch TUI for current project
```

**Workflows that benefit most from TUI:**

| Workflow | TUI Value | CLI Alternative |
|----------|-----------|-----------------|
| Project scaffolding (init) | HIGH -- browsing templates, previewing configs | `forge init --template text/chat` (already interactive) |
| Training monitoring | HIGH -- live loss curves, GPU utilization, log tailing | `forge tensorboard` (separate browser tab) |
| Hyperparameter search | HIGH -- live trial dashboard, search space visualization | `forge train llm --config ... (optuna section)` |
| Model comparison | MEDIUM -- side-by-side metrics tables | `forge eval gguf-compare` |
| Config editing | MEDIUM -- YAML editor with validation | Text editor + `forge train --config` |
| Pipeline monitoring | HIGH -- DAG visualization, step status | `forge run pipeline.yaml` |

### 5.2 TUI Architecture

```
forge tui
+---------------------------------------------+
|  ForgeML TUI                    [q]uit       |
|---------------------------------------------|
|  [1] New Project    [4] Monitor Training     |
|  [2] Train Model    [5] Evaluate Model       |
|  [3] Serve Model    [6] Pipeline Dashboard   |
|---------------------------------------------|
|                                              |
|  (context-sensitive content area)            |
|                                              |
+---------------------------------------------+
```

**Key TUI screens:**

1. **Dashboard**: Show hardware info, recent runs, available backends
2. **Config Builder**: Interactive YAML config editor with live Pydantic validation
3. **Training Monitor**: Real-time loss chart (using Textual Plotext or sparklines), GPU/CPU/RAM utilization bars, epoch progress, ETA
4. **Pipeline Monitor**: DAG node graph showing step status (pending/running/done/failed), expandable log viewer per step
5. **Search Dashboard**: Optuna trial table with best params, convergence plot
6. **Model Inspector**: Show model architecture summary, parameter count, VRAM estimate

### 5.3 TUI Integration Points

The TUI should reuse existing library modules, never duplicate CLI logic:

```python
# TUI calls the same library functions as the CLI
from forgeml.config.loader import load_config
from forgeml.backends.registry import get_for_task
from forgeml.monitoring.hardware import HardwareMonitor
```

### 5.4 UX Concerns

- **Discoverability**: Many CLI users won't know about TUI — add `forge --help` mention and a first-run hint
- **SSH compatibility**: TUI must work over SSH (Textual handles this well)
- **Feature parity**: TUI should NOT try to replicate all CLI features — focus on training monitoring and project setup
- **Fallback**: If Textual is not installed, `forge tui` should give a clear install message

The TUI should be an optional dependency:
```toml
[project.optional-dependencies]
tui = ["textual>=0.50", "textual-plotext>=0.2"]
```

Missing-dep error when running `forge tui` without the extra:
```
x Interactive TUI requires Textual. Install with: pip install 'forgeml[tui]'
```

---

## 6. Gradio Demo Generator

### 6.1 Per-Modality Gradio Apps

`forge serve gradio` should auto-detect the model's modality and generate an appropriate demo:

| Task Type | Gradio Interface |
|-----------|-----------------|
| `text/chat` | `gr.ChatInterface` with system prompt, temperature, max tokens |
| `text/instruction` | Text input -> text output (single turn) |
| `text/completion` | Textarea with streaming completion |
| `text/ner` | Text input -> highlighted entities |
| `text/summarization` | Long text input -> summary output |
| `text/translation` | Source text + language selector -> translation |
| `text/qa` | Context textarea + question input -> answer highlight |
| `vision/classification` | Image upload -> label + confidence bar chart |
| `vision/object_detection` | Image upload -> annotated image with bounding boxes |
| `vision/generation` | Prompt input -> generated image gallery |
| `audio/asr` | Audio upload/record -> transcription text |
| `audio/classification` | Audio upload -> label + confidence |
| `multimodal/vlm` | Image upload + text prompt -> text response |
| `tabular/*` | CSV upload or form inputs -> prediction |

### 6.2 Gradio Dependency

```toml
gradio = ["gradio>=4.0"]
```

Error message: `pip install 'forgeml[gradio]'`

---

## 7. Plugin System UX

### 7.1 Discovery and Installation

**Plugin namespace convention:** `forgeml-plugin-<name>` (PyPI package name)

**Commands:**
```
forge plugin list                    # List installed plugins
forge plugin search <query>          # Search PyPI for forgeml plugins
forge plugin install <name>          # pip install forgeml-plugin-<name>
forge plugin uninstall <name>        # pip uninstall forgeml-plugin-<name>
forge plugin info <name>             # Show plugin details (version, backends, tasks)
```

### 7.2 Plugin Registration

Plugins use Python entry points for auto-discovery:

```toml
# In the plugin's pyproject.toml
[project.entry-points."forgeml.backends"]
my_backend = "forgeml_plugin_mybackend:MyBackend"

[project.entry-points."forgeml.tasks"]
my_task = "forgeml_plugin_mybackend:register_tasks"
```

ForgeML discovers plugins at startup via `importlib.metadata.entry_points()`. This extends the existing `_discover_backends()` pattern in `src/forgeml/backends/registry.py`.

### 7.3 Plugin UX Flow

```
$ forge plugin install custom-llm
i Installing forgeml-plugin-custom-llm...
+ Plugin 'custom-llm' installed successfully.
i Registered backends: custom-llm
i Supported tasks: text/chat, text/instruction

$ forge train llm --config forge.yaml --backend custom-llm
# Works immediately, no restart needed
```

### 7.4 Plugin Conflicts

When a plugin registers a backend name that conflicts with a built-in:
```
! Plugin 'my-trl' tried to register backend 'trl' which is already registered.
  The built-in 'trl' backend will be used. To override, set backend: my-trl in your config.
```

### 7.5 Plugin Template Scaffold

`forge plugin init <name>` scaffolds a plugin project:
```
my-plugin/
  pyproject.toml          # With entry-points configured
  src/forgeml_plugin_<name>/
    __init__.py           # register_backend() call
    backend.py            # BaseBackend subclass
  tests/
    test_backend.py
  README.md
```

### 7.6 User Guidance

- `forge plugin list` should show which plugins are active vs. missing dependencies
- Config files should clearly indicate when a plugin backend is in use
- Error messages should distinguish "unknown backend" from "plugin not installed"

---

## 8. Error Handling and Dependency Guidance

### 8.1 New Optional Dependencies

| Backend | Extra | Install Command |
|---------|-------|----------------|
| Axolotl | `axolotl` | `pip install 'forgeml[axolotl]'` |
| torchtune | `torchtune` | `pip install 'forgeml[torchtune]'` |
| LLaMA-Factory | `llama-factory` | `pip install 'forgeml[llama-factory]'` |
| SpeechBrain | `speechbrain` | `pip install 'forgeml[speechbrain]'` |
| AudioCraft | `audiocraft` | `pip install 'forgeml[audiocraft]'` |
| InternVL | `internvl` | `pip install 'forgeml[internvl]'` |
| Qwen-VL | `qwen-vl` | `pip install 'forgeml[qwen-vl]'` |
| Florence | `florence` | `pip install 'forgeml[florence]'` |
| vLLM | `vllm` | `pip install 'forgeml[vllm]'` |
| Triton | `triton` | `pip install 'forgeml[triton]'` |
| Gradio | `gradio` | `pip install 'forgeml[gradio]'` |
| Textual (TUI) | `tui` | `pip install 'forgeml[tui]'` |
| CoreML | `coreml` | `pip install 'forgeml[coreml]'` |
| TFLite | `tflite` | `pip install 'forgeml[tflite]'` |

### 8.2 Grouped Extras for Convenience

```toml
# Meta extras for common use cases
all-text = ["forgeml[trl,unsloth,axolotl,torchtune,llama-factory,embeddings]"]
all-audio = ["forgeml[audio,speechbrain,audiocraft]"]
all-multimodal = ["forgeml[multimodal,internvl,qwen-vl,florence]"]
all-serve = ["forgeml[vllm,triton,gradio]"]
all = ["forgeml[all-text,all-audio,all-multimodal,all-serve,vision,tabular,tui]"]
```

### 8.3 Progressive Disclosure in Error Messages

```
x Backend 'speechbrain' requirements not met.

  Install SpeechBrain:  pip install 'forgeml[speechbrain]'
  Or install all audio:  pip install 'forgeml[all-audio]'
```

### 8.4 Version Conflict Detection

When a backend import fails due to version conflicts (not missing packages), show:
```
x Backend 'vllm' failed to load: vllm requires torch>=2.1 but torch 2.0.1 is installed.

  Upgrade torch: pip install 'torch>=2.1'
  Or use a different backend: forge serve llamacpp --model m.gguf
```

### 8.5 Platform-Specific Guidance

- `forge convert coreml` on Linux/Windows: `"CoreML export is only supported on macOS. Use ONNX instead: forge convert onnx"`
- `forge serve triton` on Windows: `"Triton Inference Server is only supported on Linux. Use vLLM or llama.cpp instead."`
- `forge serve vllm` without CUDA: `"vLLM requires CUDA GPUs. Use llama.cpp for CPU inference: forge serve llamacpp"`

### 8.6 Exit Code Consistency

Extend the exception hierarchy (from `src/forgeml/exceptions.py`):

```python
class ServingError(ForgeError):
    """Serving-related error (vLLM, Triton, Gradio startup)."""
    exit_code: int = 14

class PluginError(ForgeError):
    """Plugin discovery, loading, or conflict error."""
    exit_code: int = 15

class DockerError(ForgeError):
    """Docker build/push error."""
    exit_code: int = 16
```

---

## 9. Config Consistency

### 9.1 No New Top-Level Config Sections Needed

Phase 4 does not require new top-level config sections for training. New tasks fit within existing patterns:

- **NER/Summarization/Translation/QA**: Use existing `task.type`, `model`, `dataset`, `training` sections. Column mapping via `dataset.columns`
- **New backends**: Use `backend: axolotl` (string field, no new section)
- **Plugins**: No config section; discovery is automatic via entry points

### 9.2 Optional Config Additions

```python
# In TrainingConfig
max_target_length: int | None = None  # For seq2seq tasks (summarization, translation)

# In ExportConfig (extend existing)
format: str = "onnx"  # Add "coreml", "tflite" as valid values
```

**Optional ServingConfig** (for pipeline YAML embedding):
```python
class ServingConfig(BaseModel):
    backend: str = "llamacpp"  # llamacpp, vllm, triton, gradio, ollama
    port: int = 8080
    gpu_layers: int = -1
    tensor_parallel: int = 1
```

This allows pipeline configs to include serve steps:
```yaml
steps:
  - name: serve
    command: forge serve vllm
    args: ["--model", "${train.output_dir}", "--port", "8000"]
```

### 9.3 Backward Compatibility

All new fields are optional with defaults. Existing Phase 1-3 configs continue to work without modification. The `extra="forbid"` on most config models will reject unknown fields, which is the correct behavior — users see a clear error if they misspell a field name.

---

## 10. Consistent Flag Naming

All new commands should follow established flag patterns:

| Flag | Short | Meaning | Used In |
|------|-------|---------|---------|
| `--model` | `-m` | Model path or name | All train/serve/convert/predict/eval/publish commands |
| `--output` | `-o` | Output path | All convert/publish commands |
| `--config` | `-c` | Config YAML path | All train/data commands |
| `--port` | `-p` | Server port | All serve commands |
| `--yes` | `-y` | Skip confirmation | publish, data prepare |
| `--quiet` | `-q` | Suppress output | Global + train + data |
| `--quantize` | `-q` | Apply quantization | convert (per-subcommand, no conflict) |

---

## 11. Discoverability and Onboarding

### 11.1 Help Text Improvements

The `forge --help` output should group commands by purpose:

```
Training:
  train          Train ML models (LLM, vision, audio, multimodal, ML)
  data           Dataset management (prepare, augment, version, validate)
  run            Run multi-step ML pipelines

Inference:
  predict        Run model inference/prediction
  serve          Serve models for inference (llamacpp, vllm, triton, gradio, ollama)
  chat           Interactive chat with models

Export & Publish:
  convert        Convert models (GGUF, ONNX, CoreML, TFLite)
  publish        Publish models (HuggingFace Hub, Docker, model card)
  eval           Evaluate and benchmark models

Tools:
  init           Initialize a new ForgeML project
  hardware       Show GPU/CPU information
  tensorboard    Launch TensorBoard
  tui            Interactive terminal UI
  plugin         Manage plugins
```

### 11.2 Post-Training Next Steps

Extend `show_*_next_steps()` functions in `src/forgeml/cli/_helpers.py` to include new options:

```python
def show_llm_next_steps(model_path: str, has_tensorboard: bool = False) -> None:
    info("Next steps:")
    info(f"  forge convert gguf --model {model_path}")
    info(f"  forge serve vllm --model {model_path}")        # NEW
    info(f"  forge serve gradio --model {model_path}")       # NEW
    info(f"  forge publish docker --model {model_path}")     # NEW
    info(f"  forge publish modelcard --model {model_path}")  # NEW
    if has_tensorboard:
        info("  forge tensorboard")
```

### 11.3 `forge init` Improvements

The interactive init flow should:
1. **Show a "Quick Start" option** that picks sensible defaults (text/chat with Llama-3.2-3B)
2. **Group templates by difficulty**: Beginner (chat, classification) vs Advanced (DPO, NER, multimodal)
3. **Show VRAM estimates** during model selection: `"unsloth/Llama-3.2-3B (4bit) — ~3 GB VRAM"`
4. **Suggest hardware** after scaffolding: `"This model requires ~8 GB VRAM. Your GPU has 12 GB — OK"`

---

## 12. Documentation Site (MkDocs Material)

### 12.1 Information Architecture

```
docs/
  index.md                    # Landing page with feature matrix
  getting-started/
    installation.md           # pip install, extras, system requirements
    quickstart.md             # 5-minute first training run
    concepts.md               # Task types, backends, configs explained
  guides/
    text-training.md          # SFT, DPO, RLHF, NER, summarization, etc.
    vision-training.md        # Classification, detection, generation
    audio-training.md         # ASR, classification, audio generation
    multimodal-training.md    # VLM fine-tuning
    classical-ml.md           # sklearn, XGBoost, LightGBM, CatBoost, Prophet
    serving.md                # llamacpp, vllm, triton, gradio, ollama
    exporting.md              # GGUF, ONNX, CoreML, TFLite
    publishing.md             # HuggingFace Hub, Docker, model cards
    pipelines.md              # Multi-step pipeline runner
    hyperparameter-search.md  # Optuna integration
    plugins.md                # Writing and using plugins
  reference/
    cli.md                    # Auto-generated from Typer help strings
    config.md                 # YAML schema reference (from Pydantic models)
    backends.md               # Backend comparison matrix
    api.md                    # Python API reference
  examples/
    chat-bot.md               # End-to-end chat bot example
    image-classifier.md       # Vision classification walkthrough
    speech-recognition.md     # Whisper ASR example
    ner-pipeline.md           # NER training + deployment
```

### 12.2 CLI Reference Auto-Generation

Use `typer-cli` or a custom script to generate CLI reference docs from the Typer app definition. Each command gets a page with:
- Description (from docstring)
- All options/arguments with types and defaults
- Example usage
- Related commands

---

## 13. Suggested Tests

### 13.1 CLI Integration Tests

```python
# test_serve_commands.py
def test_serve_vllm_missing_model():
    """forge serve vllm with nonexistent model should exit with code 6."""

def test_serve_triton_missing_dep():
    """forge serve triton without tritonclient installed should show install hint."""

def test_serve_gradio_auto_task_detection():
    """forge serve gradio with a model dir containing config.json should auto-detect task."""

def test_serve_gradio_explicit_task():
    """forge serve gradio --task text/chat should launch chat interface."""

# test_convert_commands.py
def test_convert_coreml_non_macos():
    """forge convert coreml on non-macOS should show platform error."""

def test_convert_tflite_options():
    """forge convert tflite should accept --quantize and --delegate flags."""

# test_publish_commands.py
def test_publish_docker_build():
    """forge publish docker should generate Dockerfile and build image."""

def test_publish_modelcard_generation():
    """forge publish modelcard should generate markdown from model_meta.json."""
```

### 13.2 Init Template Tests

```python
# test_init_templates.py (extend existing)
@pytest.mark.parametrize("template", [
    "text/ner", "text/summarization", "text/translation", "text/qa",
])
def test_init_new_text_templates(tmp_path, template):
    """forge init with new text NLP templates should create valid config."""

def test_init_template_menu_includes_nlp_section():
    """Interactive menu should have 'Text NLP Tasks' section."""

def test_init_backend_selection_shows_new_backends():
    """Backend selection for text should include axolotl, torchtune, llama-factory."""
```

### 13.3 Plugin System Tests

```python
# test_plugin_system.py
def test_plugin_discovery_via_entry_points():
    """Plugins registered via entry points should appear in backend registry."""

def test_plugin_conflict_with_builtin():
    """Plugin registering an existing backend name should warn, not crash."""

def test_plugin_list_command():
    """forge plugin list should show installed plugins."""

def test_plugin_missing_returns_helpful_error():
    """Using an uninstalled plugin backend should suggest forge plugin install."""
```

### 13.4 Config Validation Tests

```python
# test_config_models.py (extend existing)
def test_ner_task_type_valid():
    """task.type: text/ner should pass validation."""

def test_max_target_length_optional():
    """TrainingConfig without max_target_length should default to None."""

def test_serving_config_optional():
    """ForgeConfig without serving section should be valid."""

def test_export_config_coreml_format():
    """ExportConfig with format: coreml should pass validation."""
```

### 13.5 TUI Tests

```python
# test_tui.py
def test_tui_missing_dep():
    """forge tui without Textual should show install hint."""

def test_tui_launch_smoke():
    """TUI should launch without errors on headless system (Textual supports headless)."""

# Textual provides a pilot testing framework:
async def test_tui_project_browser():
    """TUI project browser should list configs in current directory."""

async def test_tui_training_dashboard_displays_metrics():
    """Training dashboard should render loss/LR from callback data."""
```

### 13.6 Gradio Demo Tests

```python
# test_gradio_serve.py
def test_gradio_missing_dep():
    """forge serve gradio without gradio installed should show install hint."""

def test_gradio_task_mapping():
    """Each task type should map to a valid Gradio interface layout."""

def test_gradio_auto_detect_task():
    """Auto-detection from model_meta.json should return correct task type."""
```

---

## 14. Summary of Recommendations

| Area | Recommendation | Priority |
|------|---------------|----------|
| CLI commands | Add `serve vllm/triton/gradio`, `convert coreml/tflite`, `publish docker/modelcard`, `plugin *`, `tui` | HIGH |
| Init templates | Add `text/ner`, `text/summarization`, `text/translation`, `text/qa` with template YAMLs | HIGH |
| Backend registration | Register axolotl, torchtune, llama-factory, speechbrain, audiocraft, internvl, qwen-vl, florence via existing pattern | HIGH |
| Plugin system | Entry-point based discovery, `forge plugin` subcommands | HIGH |
| Error messages | Platform-specific guidance, grouped extras, version conflict detection | HIGH |
| Documentation | MkDocs Material site with auto-generated CLI reference | HIGH |
| TUI | `forge tui` with Textual, focus on training monitoring and pipeline dashboard | MEDIUM |
| Gradio | Per-modality auto-generated demos via `forge serve gradio` | MEDIUM |
| Config | Add `max_target_length`, extend `ExportConfig.format`, optional `ServingConfig` | MEDIUM |
| Tests | CLI integration, init templates, plugin system, TUI smoke, Gradio mapping | HIGH |
