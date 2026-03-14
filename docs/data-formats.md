# Data Formats

ForgeML supports multiple data formats for different training tasks. All text data should be provided as JSONL files (one JSON object per line).

## Text Formats

### ChatML (`chatml`)

For conversational/chat fine-tuning (`text/chat`).

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "Hello!"},
  {"role": "assistant", "content": "Hi there! How can I help you?"}
]}
```

Multi-turn conversations are supported -- simply add more `user`/`assistant` message pairs. The `system` message is optional.

### Alpaca (`alpaca`)

For instruction following (`text/instruction`).

```json
{"instruction": "Explain quantum computing in simple terms.",
 "input": "",
 "output": "Quantum computing is a type of computing that uses quantum bits..."}
```

The `input` field is optional and provides additional context for the instruction.

### DPO Pairs (`dpo_pairs`)

For Direct Preference Optimization training (`text/dpo`).

```json
{"prompt": "What is the capital of France?",
 "chosen": "The capital of France is Paris.",
 "rejected": "The capital of France is London."}
```

Each example must include a `prompt`, one `chosen` (preferred) response, and one `rejected` response.

### ShareGPT (`sharegpt`)

Compatible with ShareGPT-style conversations.

```json
{"conversations": [
  {"from": "human", "value": "Hello!"},
  {"from": "gpt", "value": "Hi there!"}
]}
```

### Completion (`completion`)

For simple text completion training (`text/completion`).

```json
{"text": "The quick brown fox jumps over the lazy dog."}
```

## Vision Formats

### Image Folder (`image_folder`)

For image classification, organize images into subdirectories named by class:

```
data/
  train/
    cats/
      img001.jpg
      img002.jpg
    dogs/
      img003.jpg
      img004.jpg
```

Alternatively, use a HuggingFace dataset with `image` and `label` columns.

### Object Detection

For Ultralytics/YOLO, use the standard YOLO annotation format with images and corresponding `.txt` label files.

## Audio Formats

Audio datasets can be loaded from HuggingFace (e.g., `mozilla-foundation/common_voice_11_0`) or provided locally as WAV/MP3 files with a metadata CSV.

## Tabular Formats

Classical ML tasks (`tabular/classification`, `tabular/regression`, `tabular/timeseries`) expect CSV files. Specify the target column in the config:

```yaml
dataset:
  path: "./data/train.csv"
  columns:
    target: "label"  # Column name for the target variable
```

## Specifying Format in Config

Set the `format` field in your `forge.yaml`:

```yaml
dataset:
  path: "./data/train.jsonl"
  format: "chatml"  # chatml, alpaca, dpo_pairs, sharegpt, completion, image_folder
```

For HuggingFace datasets, the format is often auto-detected. Use the `columns` field for custom column mappings:

```yaml
dataset:
  name: "my-org/my-dataset"
  columns:
    instruction: "question"
    output: "answer"
```
