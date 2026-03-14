# GGUF Export

Convert HuggingFace models to GGUF format for efficient CPU/GPU inference with llama.cpp.

## Convert to GGUF

```bash
forge convert gguf --model ./output
```

## Quantize

Reduce model size with quantization:

```bash
forge convert quantize --input model-f16.gguf --quant Q4_K_M
```

### Quantization Types

| Type | Size | Quality | Use Case |
|------|------|---------|----------|
| Q4_0 | Smallest | Lower | Edge devices |
| Q4_K_M | Small | Good | General use |
| Q5_K_M | Medium | Better | Quality-focused |
| Q8_0 | Large | High | Near-lossless |
| F16 | Largest | Original | Reference |

## VLM Conversion

For vision-language models (LLaVA), convert both the model and the vision projector:

```bash
forge convert gguf-vision --model ./output
# Produces: model.gguf + mmproj.gguf
```

## Evaluation

```bash
# Perplexity test
forge eval gguf-perplexity --model model.gguf

# Compare quantization levels
forge eval gguf-compare --models model-q4.gguf model-q8.gguf
```
