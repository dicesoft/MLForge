# llama.cpp Serving

ForgeML integrates with llama.cpp for efficient CPU/GPU inference of GGUF models.

## Quick Start

```bash
# Convert model to GGUF
forge convert gguf --model ./output

# Serve via HTTP API
forge serve llamacpp --model ./output/model.gguf

# Interactive chat
forge chat --model ./output/model.gguf
```

## Server Options

```bash
forge serve llamacpp --model model.gguf \
  --port 8080 \
  --host 0.0.0.0 \
  --ctx-size 4096 \
  --n-gpu-layers 35 \
  --threads 8
```

The server exposes an OpenAI-compatible API at `http://localhost:8080`.

## GGUF Quantization

Reduce model size with quantization:

```bash
# Quantize to Q4_K_M (good quality/size balance)
forge convert quantize --input model-f16.gguf --quant Q4_K_M

# Available quant types: Q4_0, Q4_K_M, Q5_K_M, Q8_0, F16
```

## Binary Management

ForgeML automatically downloads pre-built llama.cpp binaries. The binaries are cached in `~/.forgeml/llamacpp/`.

## Perplexity Evaluation

```bash
# Measure perplexity of a GGUF model
forge eval gguf-perplexity --model model.gguf

# Compare two GGUF models
forge eval gguf-compare --models model-q4.gguf model-q8.gguf
```
