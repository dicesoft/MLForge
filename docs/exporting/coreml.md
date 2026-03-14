# CoreML Export

Export models to Apple CoreML format for on-device inference on iOS and macOS.

## Prerequisites

- **macOS recommended** -- export may work on Linux/Windows, but testing and deployment require macOS
- **Install CoreML extra**: `pip install "forgeml[coreml]"` (installs `coremltools`)
- **Trained model** -- HuggingFace Transformers model directory

## Quick Start

```bash
pip install "forgeml[coreml]"

# Export to CoreML
forge convert coreml --model ./output
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Export to CoreML

```bash
forge convert coreml --model ./output/final
```

This creates a `.mlpackage` at `./output/final-coreml/model.mlpackage`.

### Step 3: Use in Xcode

Add the `.mlpackage` to your Xcode project by dragging it into the project navigator. Xcode automatically compiles it into an optimized `.mlmodelc` for the target device.

```swift
import CoreML

let config = MLModelConfiguration()
config.computeUnits = .all  // Use CPU + GPU + Neural Engine
let model = try MyModel(configuration: config)

// Run inference
let input = MyModelInput(text: "Hello world")
let output = try model.prediction(input: input)
```

## Supported Models

CoreML export supports HuggingFace Transformers models via coremltools, including text classification, token classification, and sequence-to-sequence models.

## CLI Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to HuggingFace model directory |
| `--output` | `-o` | `<model>-coreml/model.mlpackage` | Output path for the CoreML model |
| `--precision` | | `float16` | Compute precision: `float32` or `float16` |

```bash
forge convert coreml --model ./output/final \
  --output ./coreml-model/model.mlpackage \
  --precision float16
```

## Precision Options

| Precision | Model Size | Speed | Accuracy | Best For |
|-----------|-----------|-------|----------|----------|
| `float16` | ~50% smaller | Faster on Apple Silicon | Negligible loss | Default, recommended for deployment |
| `float32` | Full size | Baseline | Full precision | Debugging or when precision is critical |

!!! tip
    `float16` is the default and recommended for all Apple Silicon devices (M1/M2/M3+). It uses half the memory and runs faster on the Neural Engine with no meaningful accuracy difference.

## Compute Units

When loading the CoreML model in your app, you can control which hardware units are used:

| Compute Units | Description | Best For |
|--------------|-------------|----------|
| `CPU_ONLY` | CPU only | Maximum compatibility, battery-conscious apps |
| `CPU_AND_GPU` | CPU + GPU | Good performance on all devices |
| `ALL` | CPU + GPU + Neural Engine | Best performance on Apple Silicon |

!!! note
    CoreML export works best on macOS. On Linux/Windows, the export may succeed but testing requires macOS.

## Troubleshooting

!!! warning "Not on macOS"
    CoreML models can only be tested and deployed on macOS/iOS. The export step may work on Linux/Windows, but you will need a Mac to validate and use the model.

!!! warning "Model size limits"
    iOS apps have a 200 MB App Store binary limit. For large models, consider using `float16` precision and on-demand resources or downloading the model at runtime.

!!! warning "Unsupported operations"
    If export fails with unsupported ops, the model may use operations not yet supported by `coremltools`. Check the [coremltools compatibility list](https://apple.github.io/coremltools/docs-guides/source/supported-ops.html) for supported operations.

!!! warning "Precision issues"
    If `float16` produces noticeably different results, fall back to `float32`:
    ```bash
    forge convert coreml --model ./output/final --precision float32
    ```
