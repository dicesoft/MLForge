# Pipelines

ForgeML includes a DAG-based pipeline runner for multi-step ML workflows.

## Quick Start

```bash
# Run a pipeline
forge run pipeline.yaml

# Dry run (show execution plan)
forge run pipeline.yaml --dry-run
```

## Pipeline Configuration

Pipelines are defined in YAML with steps that can depend on each other:

```yaml
name: train-and-deploy
description: Train, evaluate, convert, and publish

steps:
  - name: train
    command: forge train llm --config forge.yaml

  - name: evaluate
    command: forge eval llm --model ./output
    depends_on:
      - train

  - name: convert
    command: forge convert gguf --model ./output
    depends_on:
      - train

  - name: publish
    command: forge publish hf --model ./output --repo-id user/model
    depends_on:
      - evaluate
      - convert
```

## Features

- **DAG execution**: Steps run in dependency order with automatic parallelism
- **Circular dependency detection**: Catches invalid pipeline configurations
- **Expression evaluation**: Use expressions to pass data between steps
- **State tracking**: Resume failed pipelines from the last successful step
- **Dry run**: Preview the execution plan without running

## Step Dependencies

Steps declare dependencies via `depends_on`. ForgeML resolves the execution order using topological sort.

```yaml
steps:
  - name: prepare
    command: forge data prepare --config forge.yaml

  - name: train
    command: forge train llm --config forge.yaml
    depends_on: [prepare]

  - name: eval
    command: forge eval llm --model ./output
    depends_on: [train]
```

## Error Handling

If a step fails, the pipeline stops and reports which step failed. Downstream steps that depend on the failed step are skipped.
