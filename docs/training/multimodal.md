# Multimodal Training

ForgeML supports fine-tuning vision-language models (VLMs) like LLaVA.

## Supported Task Types

| Task | Description |
|------|-------------|
| `multimodal/vlm` | Vision-language model fine-tuning (LLaVA) |

## VLM Fine-tuning (LLaVA)

```yaml
task:
  type: multimodal/vlm

model:
  name: llava-hf/llava-1.5-7b-hf

dataset:
  name: liuhaotian/LLaVA-Instruct-150K
  split: train

training:
  epochs: 1
  batch_size: 2
  learning_rate: 2e-5
  max_seq_length: 2048

lora:
  enabled: true
  rank: 16
  alpha: 32

output:
  dir: ./output
```

```bash
pip install "forgeml[multimodal]"
forge train multimodal --config forge.yaml
```

## Inference

```bash
# Describe an image
forge predict multimodal image.jpg --prompt "Describe this image" --model ./output

# Save output
forge predict multimodal image.jpg --prompt "What objects are in this image?" \
  --model ./output -o result.json
```

## GGUF Conversion

Convert VLM to GGUF for efficient inference:

```bash
# Converts both model and mmproj (vision projector)
forge convert gguf-vision --model ./output
```
