# TFLite Export

Export models to TensorFlow Lite format for mobile and edge deployment.

## Prerequisites

- **Install TFLite extra**: `pip install "forgeml[tflite]"` (installs `onnx2tf` and `tensorflow`)
- **Trained model** -- HuggingFace Transformers model directory

## Quick Start

```bash
pip install "forgeml[tflite]"

# Export to TFLite (converts via ONNX intermediate)
forge convert tflite --model ./output
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Export to TFLite

```bash
forge convert tflite --model ./output/final
```

This creates a `.tflite` file at `./output/final-tflite/model.tflite`.

### Step 3: Deploy on Android

Add the `.tflite` file to your Android project's `assets/` directory and load it with the TFLite Interpreter:

```java
Interpreter interpreter = new Interpreter(loadModelFile("model.tflite"));
```

## Pipeline

TFLite export uses a two-step pipeline:

1. Export model to ONNX (via `optimum`)
2. Convert ONNX to TFLite via `onnx2tf`

Both steps happen automatically when you run `forge convert tflite`.

## CLI Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to HuggingFace model directory |
| `--output` | `-o` | `<model>-tflite/model.tflite` | Output path for the TFLite model |
| `--quantize` | `-q` | `none` | Quantization mode: `none`, `float16`, or `int8` |
| `--delegate` | | `cpu` | Target delegate: `cpu`, `gpu`, or `npu` |

```bash
forge convert tflite --model ./output/final \
  --output ./tflite-model/model.tflite \
  --quantize int8 \
  --delegate gpu
```

## Quantization Modes

| Mode | Size Reduction | Speed Impact | Accuracy | Best For |
|------|---------------|-------------|----------|----------|
| `none` | Baseline | Baseline | Full precision | Debugging and validation |
| `float16` | ~50% smaller | Faster on GPU | Negligible loss | GPU-accelerated mobile deployment |
| `int8` | ~75% smaller | Fastest on CPU/NPU | Small loss possible | Edge devices, low-power hardware |

!!! tip
    Use `int8` for maximum size reduction on edge devices. Use `float16` when deploying with GPU delegates for the best speed/accuracy trade-off.

## Delegate Options

Delegates control which hardware accelerator runs inference on the target device:

| Delegate | Platform Support | Notes |
|----------|-----------------|-------|
| `cpu` | All platforms | Default, most compatible |
| `gpu` | Android (OpenGL/OpenCL), iOS (Metal) | Faster for large models; use with `float16` quantization |
| `npu` | Select Android devices (Google Tensor, Qualcomm, Samsung) | Best performance where available; hardware-specific |

## Android Deployment

1. Copy `model.tflite` into `app/src/main/assets/`
2. Add the TFLite dependency to `build.gradle`:
   ```groovy
   implementation 'org.tensorflow:tensorflow-lite:2.14.0'
   ```
3. Load and run the model in your app code

For GPU delegate support, also add:
```groovy
implementation 'org.tensorflow:tensorflow-lite-gpu:2.14.0'
```

## Troubleshooting

!!! warning "TensorFlow compatibility"
    Ensure your `tensorflow` and `onnx2tf` versions are compatible. If conversion fails, try updating:
    ```bash
    pip install --upgrade tensorflow onnx2tf
    ```

!!! warning "Large models"
    Very large models may not be suitable for TFLite deployment. TFLite is designed for models under ~500MB. For larger models, consider quantization or using a server-based approach with `forge serve vllm` or `forge serve llamacpp`.

!!! warning "Unsupported operations"
    Some model operations may not have TFLite equivalents. If conversion fails with unsupported op errors, the model architecture may not be compatible with TFLite. Check the [TFLite operator compatibility guide](https://www.tensorflow.org/lite/guide/ops_compatibility) for supported ops.

!!! note
    TFLite export requires both `onnx2tf` and `tensorflow` packages. Install them together with:
    ```bash
    pip install "forgeml[tflite]"
    ```
