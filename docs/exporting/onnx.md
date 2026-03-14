# ONNX Export

Export models to ONNX format for cross-platform deployment.

## Prerequisites

- **Install ONNX extra**: `pip install "forgeml[onnx]"` (installs `optimum` and `onnxruntime`)
- **Trained model** -- HuggingFace model directory, or a scikit-learn/XGBoost model file

## Quick Start

```bash
pip install "forgeml[onnx]"

# Export HuggingFace model to ONNX
forge convert onnx --model ./output
```

## End-to-End Workflow

### Step 1: Train a model

```bash
forge train llm --config forge.yaml
```

### Step 2: Export to ONNX

```bash
forge convert onnx --model ./output/final
```

The exporter creates an ONNX model directory at `./output/final-onnx/` by default.

### Step 3: Validate

The ONNX exporter automatically validates the exported model by comparing outputs against the original. If validation passes, the model is ready for deployment.

### Step 4: Run inference with ONNX Runtime

```python
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./output/final-onnx")
model = ORTModelForSequenceClassification.from_pretrained("./output/final-onnx")

inputs = tokenizer("This is a test", return_tensors="pt")
outputs = model(**inputs)
print(outputs.logits)
```

## Supported Models

| Model Type | Source | Notes |
|-----------|--------|-------|
| HuggingFace Transformers | `./output/final` directory | Text classification, generation, seq2seq, etc. |
| scikit-learn | `.joblib` file | Via `skl2onnx` conversion |
| XGBoost | `.json` file | Via `onnxmltools` conversion |
| Vision (timm) | Model directory | Image classification models |

## CLI Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | (required) | Path to model directory |
| `--output` | `-o` | `<model>-onnx` | Output directory for the ONNX model |
| `--opset-version` | | `17` | ONNX opset version |
| `--quantize` | `-q` | `false` | Apply dynamic quantization after export |

```bash
forge convert onnx --model ./output/final \
  --output ./onnx-model \
  --opset-version 17 \
  --quantize
```

## Opset Version Compatibility

| Opset | Minimum ONNX Runtime | Notes |
|-------|----------------------|-------|
| 13 | 1.6+ | Minimum for most transformer models |
| 14 | 1.10+ | Adds new operator support |
| 15 | 1.12+ | Improved shape inference |
| 17 | 1.14+ | Default, recommended for new exports |

!!! tip
    Use the default opset 17 unless you need to target an older ONNX Runtime version.

## Dynamic Quantization

The `--quantize` flag applies post-export dynamic quantization, which reduces model size and improves CPU inference speed with minimal accuracy loss:

```bash
forge convert onnx --model ./output/final --quantize
```

This quantizes weights to INT8 while keeping activations in floating point, typically reducing model size by ~4x.

## Troubleshooting

!!! warning "Opset version errors"
    If export fails with an unsupported opset error, try a lower version:
    ```bash
    forge convert onnx --model ./output/final --opset-version 14
    ```

!!! warning "Large model export"
    Very large models (>10GB) may require significant RAM for ONNX export. Ensure you have at least 2x the model size in available memory.

!!! warning "Validation failures"
    If output validation shows significant differences from the original model, the export may have encountered unsupported operations. Check that your model architecture is supported by the `optimum` library.

!!! warning "Missing dependency"
    If you see `ImportError` for `optimum`, install the ONNX extra:
    ```bash
    pip install "forgeml[onnx]"
    ```
