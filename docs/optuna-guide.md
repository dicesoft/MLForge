# Optuna Hyperparameter Search Guide

Optuna automates hyperparameter tuning by running multiple training trials with different parameter combinations, using Bayesian optimization to find the best settings.

## Supported Tasks

All 5 training commands: `forge train llm`, `forge train vision`, `forge train audio`, `forge train multimodal`, `forge train ml`

## How to Use

### Step 1: Install Optuna

```bash
pip install optuna
```

### Step 2: Add an `optuna:` section to your `forge.yaml`

```yaml
# Your normal training config stays the same...
task:
  type: text/sft
model:
  name: meta-llama/Llama-3.2-1B
  quantization: 4bit
dataset:
  name: yahma/alpaca-cleaned
training:
  epochs: 1
  batch_size: 4
  learning_rate: 2e-4

# ADD THIS SECTION:
optuna:
  n_trials: 10               # How many combinations to try
  direction: minimize         # minimize eval_loss (or maximize accuracy)
  metric: eval_loss           # Which metric to optimize
  sampler: tpe                # Smart Bayesian search (recommended)
  pruner: median              # Stop bad trials early
  search_space:
    learning_rate:
      type: float
      low: 1.0e-5
      high: 1.0e-3
      log: true               # Log scale for learning rate
    batch_size:
      type: categorical
      choices: [2, 4, 8, 16]
    weight_decay:
      type: float
      low: 0.0
      high: 0.1
```

### Step 3: Run training as usual

```bash
forge train llm --config forge.yaml
```

ForgeML detects the `optuna:` block, runs N trials with different params, and reports the best combination.

## Searchable Parameters

| Parameter | Type | Example Range | Notes |
|-----------|------|---------------|-------|
| `learning_rate` | float | 1e-5 to 1e-3 (log) | Always use `log: true` |
| `batch_size` | int/categorical | [2, 4, 8, 16] | Categorical often better |
| `epochs` | int | 1 to 5 | More epochs = longer trials |
| `warmup_steps` | int | 10 to 500 | |
| `weight_decay` | float | 0.0 to 0.1 | |
| `gradient_accumulation_steps` | int | 1 to 8 | |
| `lr_scheduler` | categorical | [cosine, linear, constant] | |
| `lora_rank` | int | 4 to 64 | Only for LoRA-based training |
| `lora_alpha` | int | 8 to 128 | Only for LoRA-based training |
| `lora_dropout` | float | 0.0 to 0.1 | Only for LoRA-based training |
| `max_seq_length` | int | 512 to 2048 | |

## Parameter Types

- **float**: `{type: float, low: 1e-5, high: 1e-2, log: true}` — continuous range
- **int**: `{type: int, low: 4, high: 64}` — integer range
- **categorical**: `{type: categorical, choices: [cosine, linear]}` — pick from list

## Samplers

| Sampler | Description | When to Use |
|---------|-------------|-------------|
| **tpe** | Learns from past trials, gets smarter over time | Default, recommended for most cases |
| **random** | Pure random search | Good baseline for comparison |
| **grid** | Exhaustive search over all combinations | Only works with categorical params |

## Pruners

| Pruner | Description | When to Use |
|--------|-------------|-------------|
| **median** | Stops trials performing below median | Default, good general purpose |
| **hyperband** | More aggressive pruning | Large trial budgets (50+) |
| **none** | Every trial runs to completion | Small budgets or when you need all results |

## Example: Vision Classification

```yaml
task:
  type: vision/classification
model:
  name: google/vit-base-patch16-224
dataset:
  path: ./data/my-images
training:
  epochs: 5
  batch_size: 16
  learning_rate: 5e-5

optuna:
  n_trials: 20
  direction: maximize
  metric: eval_accuracy
  sampler: tpe
  pruner: median
  search_space:
    learning_rate:
      type: float
      low: 1.0e-6
      high: 1.0e-3
      log: true
    batch_size:
      type: categorical
      choices: [8, 16, 32]
    weight_decay:
      type: float
      low: 0.0
      high: 0.1
    warmup_steps:
      type: int
      low: 0
      high: 500
```

## Example: Classical ML

```yaml
task:
  type: tabular/classification
model:
  name: xgboost
dataset:
  path: ./data/train.csv
tabular:
  algorithm: xgboost
  target_column: species
  problem_type: classification

optuna:
  n_trials: 50
  direction: maximize
  metric: accuracy
  sampler: tpe
  search_space:
    learning_rate:
      type: float
      low: 0.01
      high: 0.3
      log: true
    batch_size:
      type: categorical
      choices: [32, 64, 128]
```

## Tips

1. **Start small**: Use 5-10 trials first to validate your search space, then increase.
2. **Use log scale for learning rate**: Learning rate benefits from logarithmic sampling.
3. **Categorical for batch size**: Batch sizes are usually powers of 2; categorical is more efficient than int range.
4. **Monitor with TensorBoard**: Each trial's metrics are logged separately for comparison.
5. **Pruning saves time**: Median pruning can cut total runtime by 50%+ by stopping bad trials early.

## Common Metrics by Task

| Task Type | Recommended Metric | Direction |
|-----------|-------------------|-----------|
| `text/sft`, `text/chat` | `eval_loss` | minimize |
| `text/dpo`, `text/kto` | `eval_loss` | minimize |
| `vision/classification` | `eval_accuracy` | maximize |
| `vision/detection` | `eval_loss` | minimize |
| `audio/asr` | `eval_loss` | minimize |
| `audio/classification` | `eval_accuracy` | maximize |
| `tabular/classification` | `accuracy` or `f1` | maximize |
| `tabular/regression` | `rmse` | minimize |
| `tabular/timeseries` | `rmse` | minimize |
| `text/ner` | `eval_f1` | maximize |
| `text/summarization` | `eval_loss` | minimize |
