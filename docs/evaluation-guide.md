# Evaluation System Guide

ForgeML has 6 evaluation commands covering all modalities. No YAML config needed — evaluation is fully CLI-driven.

## Commands at a Glance

| Command | For | Metrics | Example |
|---------|-----|---------|---------|
| `forge eval llm` | HuggingFace LLMs | Accuracy on benchmarks | ARC, HellaSwag, MMLU |
| `forge eval gguf-perplexity` | GGUF models | Perplexity | Lower = better |
| `forge eval gguf-compare` | Multiple GGUFs | Side-by-side comparison | Size vs quality |
| `forge eval gguf-benchmark` | GGUF models | Speed profiling | Tokens/sec |
| `forge eval audio` | Whisper/Audio | WER, CER | Speech quality |
| `forge eval ml` | sklearn/XGBoost/etc | Accuracy, F1, RMSE | Classification/regression |

## Step-by-Step for Each Command

### Evaluate a Fine-Tuned LLM (lm-eval-harness)

```bash
# List available benchmarks first
forge eval llm --list-tasks

# Run evaluation on specific benchmarks
forge eval llm \
  --model ./outputs/my-llama/final \
  --tasks arc_challenge,hellaswag \
  --num-fewshot 0 \
  --batch-size auto

# With sample limit (faster, for testing)
forge eval llm \
  --model ./outputs/my-llama/final \
  --tasks arc_challenge \
  --limit 100
```

**Output**: Table with per-task accuracy/accuracy_norm scores.

### Evaluate GGUF Model Quality

```bash
# Measure perplexity (lower = better)
forge eval gguf-perplexity \
  --model ./model-q4_k_m.gguf \
  --context-size 512

# With custom dataset (any .txt file)
forge eval gguf-perplexity \
  --model ./model.gguf \
  --dataset ./wikitext2.txt
```

**Output**: Perplexity score, standard error, tokens/sec.

### Compare Multiple GGUF Quantizations

```bash
# Compare different quantizations side-by-side
forge eval gguf-compare \
  --models ./q4_k_m.gguf ./q5_k_m.gguf ./q8_0.gguf \
  --context-size 512
```

**Output**: Table with model name, file size, perplexity (best highlighted green), speed.

### Benchmark GGUF Performance

```bash
forge eval gguf-benchmark --model ./model.gguf
```

**Output**: Prompt processing speed, token generation speed, memory usage.

### Evaluate Audio Models (Whisper / Audio Classification)

```bash
# Word Error Rate
forge eval audio \
  --model ./outputs/whisper-finetuned \
  --dataset google/fleurs \
  --metric wer \
  --max-samples 200

# Character Error Rate (better for non-Latin scripts)
forge eval audio \
  --model ./outputs/whisper-finetuned \
  --metric cer
```

**Output**: WER or CER score (0.0 = perfect, 1.0 = all wrong), number of samples, duration.

### Evaluate Classical ML Models

```bash
# Classification (auto-detects from model metadata)
forge eval ml \
  --model ./output/model.joblib \
  --test-data ./test.csv \
  --target species

# Works with all ML model formats:
#   .joblib (sklearn, LightGBM)
#   .json (XGBoost)
#   .cbm (CatBoost)
```

**Output**: Classification -> accuracy, precision, recall, F1. Regression -> RMSE, MAE, R2, MAPE.

## Typical Workflow

```
1. Train:    forge train llm --config forge.yaml
2. Convert:  forge convert gguf --model ./outputs/my-model/final
3. Quantize: forge convert quantize --input model-f16.gguf --quant q4_k_m
4. Evaluate: forge eval gguf-perplexity --model model-q4_k_m.gguf
5. Compare:  forge eval gguf-compare --models model-q4.gguf model-q5.gguf model-q8.gguf
6. Publish:  forge publish hf --model ./outputs/my-model/final
```

## Baseline Comparison

When training with the `--baseline` flag, ForgeML evaluates the model before and after training and shows a comparison table:

```bash
forge train llm --config forge.yaml --baseline
forge train vision --config forge.yaml --baseline
forge train audio --config forge.yaml --baseline
```

The comparison table shows each metric's baseline value, trained value, delta, and whether it improved (green check) or degraded (red X).

## Result Interpretation

### LLM Benchmarks

| Metric | Good Range | Notes |
|--------|-----------|-------|
| ARC (accuracy) | 0.40 -- 0.65 | Higher for larger models |
| HellaSwag (acc_norm) | 0.55 -- 0.80 | Commonsense reasoning |
| MMLU (accuracy) | 0.30 -- 0.70 | Knowledge breadth; varies by model size |
| TruthfulQA (mc2) | 0.35 -- 0.60 | Factual accuracy |
| WinoGrande (acc) | 0.55 -- 0.75 | Coreference resolution |
| GSM8K (exact_match) | 0.10 -- 0.60 | Math reasoning; highly model-dependent |

### GGUF Perplexity

Lower perplexity = better. Typical ranges:

| Quantization | Perplexity Increase vs f16 |
|-------------|---------------------------|
| q8_0 | +0.0 -- 0.1 (negligible) |
| q6_k | +0.1 -- 0.3 |
| q5_k_m | +0.2 -- 0.5 |
| q4_k_m | +0.3 -- 0.8 |
| q3_k_m | +0.8 -- 2.0 |
| q2_k | +2.0 -- 5.0 (significant) |

### Audio Models

| Metric | Excellent | Good | Needs Work |
|--------|-----------|------|------------|
| WER | < 0.05 | 0.05 -- 0.15 | > 0.20 |
| CER | < 0.03 | 0.03 -- 0.10 | > 0.15 |

### Classical ML

Classification: Accuracy > 0.90 and F1 > 0.85 is generally good, but depends heavily on the dataset and class balance. Always check per-class metrics for imbalanced data.

Regression: Compare RMSE and MAE to the scale of your target variable. R-squared > 0.80 indicates strong fit; MAPE < 10% is excellent for business forecasting.

## Tips

1. **Start with perplexity**: For GGUF models, perplexity is the fastest quality check.
2. **Use `--limit` for quick testing**: Add `--limit 100` to LLM eval for fast iteration.
3. **Compare quantizations**: Always run `gguf-compare` before choosing a quantization level — the quality/size tradeoff varies by model.
4. **Use `--baseline`**: Training with `--baseline` gives you a before/after comparison for free.
5. **Audio evaluation**: WER is standard for English ASR; use CER for character-level scripts (Chinese, Japanese, etc.).
