# vLLM Serving

ForgeML integrates with vLLM for high-throughput LLM serving with PagedAttention.

## Prerequisites

- **Linux required** -- vLLM does not support Windows or macOS
- **CUDA GPU** -- NVIDIA GPU with compute capability >= 7.0 (Volta or newer)
- **Install vLLM extra**: `pip install "forgeml[vllm]"`
- **Trained model** -- HuggingFace model directory (not a GGUF file)

## Quick Start

```bash
pip install "forgeml[vllm]"

# Serve a trained model
forge serve vllm --model ./output --port 8000
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Serve with vLLM

```bash
forge serve vllm --model ./output/final --port 8000
```

The server starts and waits until the model is fully loaded (up to 120 seconds), then prints the API endpoint URL.

### Step 3: Query the API

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./output/final",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 200
  }'
```

Press `Ctrl+C` to stop the server.

## CLI Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to HuggingFace model directory or model name |
| `--port` | `-p` | `8000` | Server port |
| `--tensor-parallel` | `--tp` | `1` | Number of GPUs for tensor parallelism |
| `--gpu-memory-utilization` | | `0.9` | Fraction of GPU memory to use (0.0--1.0) |
| `--max-model-len` | | auto | Maximum context length (auto-detected from model config) |

## Configuration

```bash
forge serve vllm --model ./output/final \
  --port 8000 \
  --tensor-parallel 2 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9
```

### Multi-GPU Tensor Parallelism

For models that don't fit on a single GPU, use tensor parallelism to split the model across multiple GPUs:

```bash
# Split across 2 GPUs
forge serve vllm --model ./output/final --tensor-parallel 2

# Split across 4 GPUs
forge serve vllm --model ./output/final --tensor-parallel 4
```

!!! note
    The number of GPUs must evenly divide the model's attention heads. Most models work with 2 or 4 GPUs.

## API Examples

vLLM exposes an OpenAI-compatible API, so you can use any OpenAI client library.

### Chat Completions

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./output/final",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Explain transformers in ML."}
    ],
    "max_tokens": 500,
    "temperature": 0.7
  }'
```

### Text Completions

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./output/final",
    "prompt": "The meaning of life is",
    "max_tokens": 100,
    "temperature": 0.8
  }'
```

### Streaming Responses

Add `"stream": true` to receive server-sent events:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./output/final",
    "messages": [{"role": "user", "content": "Write a poem about AI."}],
    "max_tokens": 200,
    "stream": true
  }'
```

### Python Client (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

response = client.chat.completions.create(
    model="./output/final",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=200,
)
print(response.choices[0].message.content)
```

## Features

- PagedAttention for efficient memory management
- Continuous batching for high throughput
- Tensor parallelism for multi-GPU serving
- OpenAI-compatible API

## Troubleshooting

!!! warning "Out of memory (OOM)"
    If the model fails to load with an OOM error, try:

    - Reduce GPU memory utilization: `--gpu-memory-utilization 0.8`
    - Set a smaller context length: `--max-model-len 2048`
    - Use tensor parallelism to split across GPUs: `--tensor-parallel 2`

!!! warning "Port already in use"
    If port 8000 is occupied, choose a different port:
    ```bash
    forge serve vllm --model ./output/final --port 8001
    ```

!!! warning "Model too large for available GPUs"
    Use tensor parallelism to distribute across multiple GPUs. If the model still doesn't fit, consider quantizing your model before serving, or use `forge serve llamacpp` with a GGUF quantized model instead.

!!! warning "Windows/macOS"
    vLLM only supports Linux. On other platforms, use `forge serve llamacpp` or `forge serve ollama` for local model serving.
