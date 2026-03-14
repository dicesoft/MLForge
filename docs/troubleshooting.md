# Troubleshooting

Common issues and solutions when using ForgeML.

## Installation Issues

### "No module named 'unsloth'"

Install with Unsloth extras:

```bash
pip install -e ".[unsloth]"
```

This applies to any optional backend. If you get a missing module error, check the [optional dependencies table](getting-started.md#optional-dependencies) and install the appropriate extra.

### "No module named 'torch'"

PyTorch is not included in the base install. Install it with one of the backend extras:

```bash
pip install -e ".[torch]"    # Core torch + transformers
pip install -e ".[trl]"      # Includes torch
pip install -e ".[unsloth]"  # Includes torch
pip install -e ".[all]"      # Everything
```

## Training Issues

### CUDA Out of Memory

Reduce batch size or sequence length in your config:

```yaml
training:
  batch_size: 2          # Reduce from 4
  max_seq_length: 1024   # Reduce from 2048
  gradient_accumulation_steps: 8  # Increase to compensate
```

Other strategies:

- Use 4-bit quantization: `model.quantization: "4bit"`
- Enable gradient checkpointing (if supported by your backend)
- Use a smaller model

### Training is Very Slow

- Check GPU detection: `forge hardware`
- Ensure CUDA is properly installed: `python -c "import torch; print(torch.cuda.is_available())"`
- Try reducing `max_seq_length` or `batch_size`
- Consider using the Unsloth backend for faster training (2-5x speedup on single GPU)

### Backend Not Found

ForgeML auto-selects the best backend based on your task type and installed packages. If auto-selection fails:

1. Check what's installed: `pip list | grep -E "unsloth|trl|torchtune|axolotl"`
2. Explicitly set the backend in your config: `backend: "trl"`
3. Install the required backend: `pip install -e ".[trl]"`

## Conversion Issues

### llama.cpp Binaries Not Found

```bash
# Auto-download during conversion
forge convert gguf --model ./output --install-llamacpp

# Or manually trigger download
python -c "from forgeml.llamacpp.manager import LlamaCppManager; LlamaCppManager().download_binaries()"
```

### GGUF Conversion Fails with LoRA Adapter

If you trained with LoRA, you need to merge the adapter first:

```bash
# Option 1: Auto-merge during conversion
forge convert gguf --model ./output --auto-merge

# Option 2: Merge manually, then convert
forge convert merge-lora --adapter ./output
forge convert gguf --model ./output/merged
```

## Serving Issues

### Ollama Not Detected

Make sure Ollama is installed and on PATH:

```bash
# macOS/Linux
curl -fsSL https://ollama.com/install.sh | sh

# Verify installation
ollama --version
```

### llama.cpp Server Won't Start

- Ensure the GGUF file path is correct
- Check if the port is already in use: try a different port with `-p 8081`
- Check available VRAM with `forge hardware` -- the model may be too large

### vLLM Fails to Start

vLLM requires Linux with an NVIDIA GPU. It is not supported on Windows or macOS. Ensure you have:

- Linux OS
- NVIDIA GPU with CUDA support
- `pip install -e ".[vllm]"`

## Data Issues

### Dataset Download Fails

- Check your internet connection
- For HuggingFace datasets, ensure you're authenticated: `huggingface-cli login`
- Try with `--yes` to skip size confirmation: `forge data prepare --config forge.yaml --yes`

### "No valid samples found"

- Verify your data file format matches the `dataset.format` in config
- Check the [Data Formats](data-formats.md) page for the expected structure
- For JSONL files, ensure each line is valid JSON

## Exit Codes

ForgeML uses specific exit codes to indicate different error types:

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

## Getting Help

If your issue isn't covered here:

1. Run `forge hardware` to check your system setup
2. Try with `-vv` for verbose output: `forge train llm -vv --config forge.yaml`
3. Open an issue at [github.com/DiceSoft/ForgeML/issues](https://github.com/DiceSoft/ForgeML/issues)
