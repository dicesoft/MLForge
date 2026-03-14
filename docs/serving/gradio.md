# Gradio Demo

ForgeML can generate Gradio demo applications for trained models.

## Prerequisites

- **Install Gradio extra**: `pip install "forgeml[gradio]"`
- **Trained model directory** -- any ForgeML-trained model with task metadata

## Quick Start

```bash
pip install "forgeml[gradio]"

# Generate and launch a demo
forge serve gradio --model ./output --task text/chat
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Launch the demo

```bash
forge serve gradio --model ./output/final
```

ForgeML auto-detects the task type from the model's metadata and generates an appropriate UI. Open `http://localhost:7860` in your browser.

### Step 3: Share publicly (optional)

```bash
forge serve gradio --model ./output/final --share
```

This creates a temporary public URL (e.g., `https://xxxxx.gradio.live`) that anyone can access. The link expires when you stop the server.

## Supported Tasks

| Task Type | Demo Type |
|-----------|-----------|
| `text/chat` | Chat interface with message history |
| `text/instruction` | Text input/output box |
| `vision/classification` | Image upload + predicted label |
| `audio/asr` | Audio upload + transcript output |

## CLI Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to model directory |
| `--task` | `-t` | `auto` | Task type, or `auto` to detect from model metadata |
| `--port` | `-p` | `7860` | Server port |
| `--share` | | `false` | Create a public Gradio share link |

```bash
forge serve gradio --model ./output/final \
  --task text/chat \
  --port 7860 \
  --share
```

## Task Auto-Detection

When `--task auto` is used (the default), ForgeML reads the model's metadata to determine the task type. This works when:

- The model was trained with ForgeML (metadata is saved automatically)
- The model directory contains a `forge.yaml` or `train_result.json` with task info

If auto-detection fails, specify the task explicitly with `--task`.

## Custom Configuration

Use `backend_config` in your training YAML to set Gradio UI options:

```yaml
backend_config:
  gradio_title: "My Fine-Tuned Model"
  gradio_description: "Try out my custom LLM - trained on domain-specific data."
```

These values are read from the model directory's config at launch time.

## Embedding in a Web Page

The Gradio demo can be embedded in an existing web page using an iframe:

```html
<iframe src="http://localhost:7860" width="100%" height="600px"></iframe>
```

When using `--share`, substitute the public Gradio URL for the localhost address.

## Troubleshooting

!!! warning "Port conflict"
    If port 7860 is already in use, specify a different port:
    ```bash
    forge serve gradio --model ./output/final --port 7861
    ```

!!! warning "Model loading error"
    Ensure the model directory contains all required files (model weights, tokenizer, config). If you see an import error, install the required extra:
    ```bash
    pip install "forgeml[gradio]"
    ```

!!! warning "Task auto-detection fails"
    If ForgeML cannot detect the task type, specify it explicitly:
    ```bash
    forge serve gradio --model ./output/final --task vision/classification
    ```
