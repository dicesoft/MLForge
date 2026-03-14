# Audio Training

ForgeML supports training audio models for automatic speech recognition (ASR) and audio classification.

## Supported Task Types

| Task | Description |
|------|-------------|
| `audio/asr` | Automatic speech recognition (Whisper) |
| `audio/classification` | Audio classification |

## ASR Training (Whisper)

Fine-tune OpenAI Whisper for speech-to-text:

```yaml
task:
  type: audio/asr

model:
  name: openai/whisper-small

dataset:
  name: mozilla-foundation/common_voice_11_0
  subset: en
  split: train

training:
  epochs: 5
  batch_size: 8
  learning_rate: 1e-5

output:
  dir: ./output
```

```bash
pip install "forgeml[audio]"
forge train audio --config forge.yaml
```

## Audio Classification

```yaml
task:
  type: audio/classification

model:
  name: facebook/wav2vec2-base

dataset:
  name: superb
  subset: ks
  split: train

training:
  epochs: 10
  batch_size: 16
  learning_rate: 3e-5

output:
  dir: ./output
```

## Evaluation

```bash
# Evaluate ASR model (WER/CER metrics)
forge eval audio --model ./output

# Inference
forge predict audio recording.wav --model ./output
forge predict audio recording.wav --model ./output -o transcript.txt
```

## Data Augmentation

ForgeML supports audio augmentation via audiomentations:

```yaml
augmentation:
  type: audio
  transforms:
    - name: AddGaussianNoise
      p: 0.3
    - name: TimeStretch
      p: 0.2
    - name: PitchShift
      p: 0.2
```

```bash
pip install "forgeml[augmentation]"
forge data augment --config forge.yaml
```
