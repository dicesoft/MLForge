# Vision Training

ForgeML supports training vision models for classification, object detection, and image generation.

## Supported Task Types

| Task | Backend | Description |
|------|---------|-------------|
| `vision/classification` | HuggingFace (timm) | Image classification |
| `vision/object_detection` | Ultralytics (YOLO) | Object detection |
| `vision/generation` | Diffusers | Image generation (LoRA fine-tuning) |

## Image Classification

```yaml
task:
  type: vision/classification

model:
  name: google/vit-base-patch16-224

dataset:
  name: food101
  split: train

training:
  epochs: 10
  batch_size: 16
  learning_rate: 5e-5

output:
  dir: ./output
```

```bash
forge train vision --config forge.yaml
```

## Object Detection (YOLO)

```yaml
task:
  type: vision/object_detection

model:
  name: yolov8n

dataset:
  name: coco128

training:
  epochs: 50
  batch_size: 16

output:
  dir: ./output
```

```bash
# Install ultralytics backend
pip install "forgeml[ultralytics]"

forge train vision --config forge.yaml
```

## Image Generation (Diffusers)

Fine-tune Stable Diffusion with LoRA:

```yaml
task:
  type: vision/generation

model:
  name: stabilityai/stable-diffusion-xl-base-1.0

dataset:
  path: ./my-images

training:
  epochs: 100
  batch_size: 1
  learning_rate: 1e-4

lora:
  enabled: true
  rank: 4

output:
  dir: ./output
```

## Inference

```bash
# Classify an image
forge predict vision image.jpg --model ./output

# Classify with output to file
forge predict vision image.jpg --model ./output -o results.json
```
