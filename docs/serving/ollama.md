# Ollama Serving

ForgeML can create Ollama models from GGUF files for easy local deployment.

## Prerequisites

- **Ollama installed**: Download from [ollama.com](https://ollama.com) and verify with `ollama --version`
- **GGUF model file**: Convert your trained model with `forge convert gguf` first
- **Disk space**: The GGUF file will be copied into Ollama's model store

## Quick Start

```bash
# Convert model to GGUF first
forge convert gguf --model ./output

# Create an Ollama model
forge serve ollama --model ./output/model.gguf --name my-model

# Then use with Ollama CLI
ollama run my-model
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Convert to GGUF

```bash
# Standard conversion (f16 precision)
forge convert gguf --model ./output/final --install-llamacpp

# Or auto-merge LoRA adapter + convert in one step
forge convert gguf --model ./output/final --auto-merge --install-llamacpp
```

### Step 3: Quantize (recommended)

```bash
forge convert quantize --input ./output/final.gguf --quant q4_k_m
```

### Step 4: Create Ollama model

```bash
forge serve ollama --model ./output/final-q4_k_m.gguf --name my-model
```

ForgeML generates a Modelfile and registers the model with Ollama automatically.

### Step 5: Run with Ollama

```bash
ollama run my-model
```

## CLI Options

```bash
forge serve ollama \
  --model ./model.gguf \    # Path to GGUF file (required)
  --name my-model \         # Ollama model name (required)
  --template chatml          # Chat template override (optional)
```

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to GGUF model file |
| `--name` | `-n` | (required) | Name for the Ollama model |
| `--template` | `-t` | auto-detect | Chat template: `chatml`, `llama`, `llama3`, `mistral`, or raw template |

!!! tip "Template auto-detection"
    ForgeML auto-detects the chat template from the GGUF metadata. Use `--template` only if the detection fails or you want to override it.

## Modelfile Customization

The generated Modelfile can be customized by editing it directly. After creating the model, find it with:

```bash
ollama show my-model --modelfile
```

Common Modelfile parameters you can adjust:

```
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER repeat_penalty 1.1
SYSTEM "You are a helpful assistant."
```

To apply changes, save the Modelfile and re-create:

```bash
ollama create my-model -f ./Modelfile
```

## Using the Ollama API

Once the model is registered, you can query it via the Ollama REST API:

```bash
# Text generation
curl http://localhost:11434/api/generate \
  -d '{"model": "my-model", "prompt": "Explain quantum computing", "stream": false}'

# Chat completion
curl http://localhost:11434/api/chat \
  -d '{
    "model": "my-model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false
  }'
```

You can also chat through ForgeML:

```bash
forge chat --model my-model --backend ollama
```

## Managing Ollama Models

```bash
# List all installed models
ollama list

# Show model details
ollama show my-model

# Remove a model
ollama rm my-model

# Copy/rename a model
ollama cp my-model my-model-v2
```

## Troubleshooting

!!! warning "Model not loading"
    If `ollama run my-model` hangs or fails, check that the Ollama service is running:
    ```bash
    ollama serve  # Start the Ollama daemon
    ```

!!! warning "GPU not detected"
    Ollama requires compatible GPU drivers. Check with `ollama ps` to see if the model is running on GPU or CPU. On Linux, ensure NVIDIA drivers and the CUDA toolkit are installed.

!!! warning "Slow performance"
    Large models may run slowly on CPU. Quantize to a smaller format (`q4_k_m` or `q3_k_m`) for better speed on limited hardware:
    ```bash
    forge convert quantize --input model-f16.gguf --quant q4_k_m
    ```

!!! warning "Chat template issues"
    If the model produces garbled output, the chat template may be wrong. Re-create with an explicit template:
    ```bash
    forge serve ollama --model model.gguf --name my-model --template chatml
    ```
