# LLM / Text Training

ForgeML supports fine-tuning large language models with multiple backends and training methods.

## Supported Task Types

| Task | Description |
|------|-------------|
| `text/chat` | Conversational fine-tuning (ShareGPT format) |
| `text/instruction` | Instruction following (Alpaca format) |
| `text/completion` | Text completion / causal LM |
| `text/code` | Code generation |
| `text/dpo` | Direct Preference Optimization |
| `text/ner` | Named Entity Recognition |
| `text/summarization` | Text summarization |
| `text/translation` | Language translation |
| `text/qa` | Question answering |
| `text/embedding` | Sentence embeddings (Sentence-Transformers) |

## Backends

| Backend | Install | Priority | Strengths |
|---------|---------|----------|-----------|
| Unsloth | `forgeml[unsloth]` | 0 (highest) | 2x faster, memory efficient |
| TRL SFT | `forgeml[trl]` | 10 | HuggingFace native, flexible |
| TRL DPO | `forgeml[trl]` | 20 | DPO/RLHF alignment |
| torchtune | `forgeml[torchtune]` | 70 | PyTorch native recipes |
| Axolotl | `forgeml[axolotl]` | 80 | DeepSpeed/FSDP multi-GPU |

ForgeML automatically selects the highest-priority available backend, or you can specify one explicitly:

```yaml
backend_config:
  backend: axolotl
```

## Basic Configuration

```yaml
task:
  type: text/chat

model:
  name: meta-llama/Llama-3.2-1B-Instruct
  trust_remote_code: false

dataset:
  name: mlabonne/guanaco-llama2-1k
  split: train

training:
  epochs: 3
  batch_size: 4
  learning_rate: 2e-4
  max_seq_length: 2048
  gradient_accumulation_steps: 4
  warmup_steps: 10
  lr_scheduler: cosine
  seed: 42

lora:
  enabled: true
  rank: 16
  alpha: 32
  dropout: 0.0

output:
  dir: ./output
  save_steps: 100

monitoring:
  tensorboard: true
  log_steps: 10
```

## LoRA and QLoRA

Enable LoRA for memory-efficient fine-tuning:

```yaml
lora:
  enabled: true
  rank: 16         # Lower = less params, higher = more capacity
  alpha: 32        # Scaling factor (typically 2x rank)
  dropout: 0.05
  target_modules:  # Optional: specify layers (auto-detected if omitted)
    - q_proj
    - v_proj
```

For QLoRA (4-bit quantized LoRA):

```yaml
model:
  name: meta-llama/Llama-3.2-8B-Instruct
  quantization: 4bit

lora:
  enabled: true
  rank: 16
  alpha: 32
```

## DPO Training

For preference alignment with Direct Preference Optimization:

```yaml
task:
  type: text/dpo

dataset:
  name: argilla/ultrafeedback-binarized-preferences

training:
  epochs: 1
  batch_size: 2
  learning_rate: 5e-5
  beta: 0.1  # DPO temperature
```

## Multi-GPU with Axolotl

For distributed training with DeepSpeed or FSDP:

```yaml
task:
  type: text/chat

backend_config:
  backend: axolotl
  deepspeed: deepspeed_configs/zero3.json
  # Or use FSDP:
  # fsdp:
  #   - full_shard
  #   - auto_wrap
```

## Commands

```bash
# Train
forge train llm --config forge.yaml

# Train with overrides
forge train llm --config forge.yaml --epochs 5 --batch-size 2

# Predict
forge predict llm --prompt "What is machine learning?" --model ./output

# Evaluate
forge eval llm --model ./output
```
