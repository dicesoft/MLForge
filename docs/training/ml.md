# Classical ML Training

ForgeML supports training classical machine learning models using scikit-learn, XGBoost, LightGBM, CatBoost, and Prophet.

## Supported Task Types

| Task | Description |
|------|-------------|
| `tabular/classification` | Tabular classification |
| `tabular/regression` | Tabular regression |
| `tabular/timeseries` | Time series forecasting (Prophet) |

## Backends

| Backend | Install | Algorithms |
|---------|---------|------------|
| scikit-learn | `forgeml[tabular]` | Random Forest, SVM, Logistic Regression, etc. |
| XGBoost | `forgeml[xgboost]` | Gradient boosted trees |
| LightGBM | `forgeml[lightgbm]` | Gradient boosted trees (fast) |
| CatBoost | `forgeml[catboost]` | Gradient boosted trees (categorical) |
| Prophet | `forgeml[timeseries]` | Time series forecasting |

## Classification Example

```yaml
task:
  type: tabular/classification

model:
  name: random_forest  # or: xgboost, lightgbm, catboost, svm, logistic_regression

dataset:
  path: ./data/train.csv
  target_column: label

training:
  seed: 42

backend_config:
  n_estimators: 100
  max_depth: 10

output:
  dir: ./output
```

```bash
pip install "forgeml[ml]"
forge train ml --config forge.yaml
```

## Regression Example

```yaml
task:
  type: tabular/regression

model:
  name: xgboost

dataset:
  path: ./data/housing.csv
  target_column: price

training:
  seed: 42

output:
  dir: ./output
```

## Time Series

```yaml
task:
  type: tabular/timeseries

model:
  name: prophet

dataset:
  path: ./data/sales.csv
  date_column: ds
  target_column: y

output:
  dir: ./output
```

## Hyperparameter Search

Use Optuna for automated hyperparameter optimization:

```yaml
search:
  enabled: true
  n_trials: 50
  metric: accuracy
  direction: maximize
  params:
    n_estimators:
      type: int
      low: 50
      high: 500
    max_depth:
      type: int
      low: 3
      high: 15
    learning_rate:
      type: float
      low: 0.01
      high: 0.3
      log: true
```

```bash
pip install "forgeml[optuna]"
forge train ml --config forge.yaml
```

## Inference and Evaluation

```bash
# Predict on new data
forge predict ml data.csv --model ./output
forge predict ml data.csv --model ./output -o predictions.csv

# Evaluate (accuracy, F1, RMSE, etc.)
forge eval ml --model ./output

# Export to ONNX
forge convert onnx --model ./output
```
