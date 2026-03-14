# HuggingFace Hub Publishing

ForgeML can publish trained models directly to the HuggingFace Hub with auto-generated model cards.

## Prerequisites

1. Create a HuggingFace account at [huggingface.co](https://huggingface.co)
2. Generate an access token with **write permissions** at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Log in from the command line:

```bash
pip install huggingface-hub
huggingface-cli login
```

When prompted, paste your access token. Alternatively, set the `HF_TOKEN` environment variable:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

## Quick Start

```bash
# Publish a trained model
forge publish hf --model ./output --repo-id username/my-model
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Generate an enhanced model card (optional)

```bash
forge publish modelcard \
  --model ./output/final \
  --repo-id username/my-model \
  --license apache-2.0
```

This generates a `README.md` inside the model directory with training config, metrics, hardware info, and usage instructions.

### Step 3: Publish to the Hub

```bash
forge publish hf \
  --model ./output/final \
  --repo-id username/my-model \
  --private
```

ForgeML shows the file count and total size, then asks for confirmation before uploading.

## CLI Options -- `forge publish hf`

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to model directory |
| `--repo-id` | `-r` | auto-derived | HuggingFace repo ID (e.g. `username/model-name`) |
| `--private` | | `false` | Create a private repository |
| `--message` | | `"Upload model via ForgeML"` | Commit message for the upload |
| `--yes` | `-y` | `false` | Skip confirmation prompt |

```bash
forge publish hf --model ./output/final \
  --repo-id username/my-model \
  --private \
  --message "Initial release v1.0" \
  --yes
```

!!! tip
    If `--repo-id` is omitted, ForgeML derives it from your HuggingFace username and the model directory name (e.g. `username/final`).

## CLI Options -- `forge publish modelcard`

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to model directory |
| `--config` | `-c` | auto-detect | Path to `forge.yaml` config |
| `--repo-id` | `-r` | `""` | HuggingFace repo ID for usage snippets |
| `--license` | `-l` | `apache-2.0` | License identifier |
| `--output` | `-o` | `<model>/README.md` | Output path for the model card |
| `--auto-hardware/--no-auto-hardware` | | `true` | Auto-detect hardware info |

## Model Card

ForgeML automatically generates a model card (`README.md`) with:

- Training configuration (model, dataset, hyperparameters)
- Training metrics (loss, evaluation scores)
- Hardware information (GPU, training duration)
- Evaluation results (if available)
- Carbon footprint estimate
- Usage instructions

The model card is generated in HuggingFace-compatible format with YAML frontmatter for automatic metadata parsing on the Hub.

The `forge publish modelcard` command generates an enhanced model card that also reads `train_result.json` for detailed metrics and auto-detects your hardware configuration.

## Chunked Upload

Large models are uploaded in chunks with resume capability. If an upload is interrupted, re-running the same `forge publish hf` command will resume from where it left off. This is especially useful for multi-gigabyte model uploads over unreliable connections.

## Troubleshooting

!!! warning "Authentication errors"
    If you see `401 Unauthorized` or token errors:

    - Verify your token has **write** permissions (not just read)
    - Re-login: `huggingface-cli login`
    - Or set the environment variable: `export HF_TOKEN=hf_xxx`

!!! warning "Rate limits"
    HuggingFace Hub has rate limits for API calls. If you hit rate limits during large uploads, wait a few minutes and re-run the command -- the upload will resume where it left off.

!!! warning "Large model uploads"
    Models over 5 GB trigger a "large upload" warning. ForgeML uses chunked upload with automatic resume. Ensure you have a stable connection and sufficient time for the upload to complete.
