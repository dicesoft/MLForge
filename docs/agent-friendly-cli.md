# Agent-Friendly CLI Improvements

ForgeML's CLI is human-first (Rich formatting, interactive prompts, TUI config editor) with minimal machine-readable output (`--json` only on `forge hardware`). AI agents living in the CLI (Claude Code, Cursor, Aider) struggle to use ForgeML programmatically. This document proposes incremental improvements to make ForgeML equally usable by humans and machines.

---

## P0 — Quick Wins (highest impact, smallest effort)

### 1. Global `--json` flag

Add to root `app.callback()` in `src/forgeml/cli/app.py`. Store in module-level state (same pattern as `--verbose`/`--quiet`). Add `json_output(data: dict)` helper to `console.py`.

**Priority commands:** `train`, `eval`, `predict`, `data prepare`, `convert`, `plugin list`

**Pattern:**
```bash
forge train llm --config forge.yaml --yes --json
# → {"status": "success", "model_path": "./output", "metrics": {"loss": 0.42}, "duration_seconds": 312}

forge eval llm --model ./output --json
# → {"metrics": {"perplexity": 12.3, "accuracy": 0.87}}
```

**Reference:** `forge hardware --json` already works — extend this pattern everywhere.

**Why agents need this:** Rich tables are unparseable; agents need structured data to chain commands.

### 2. `--set key=value` config overrides

Add `--set` / `-s` repeatable option to train/eval/predict commands. Parse `training.epochs=1` into nested dict `{"training": {"epochs": 1}}`. Wire into `load_config(overrides=...)` which already exists in `config/loader.py`.

**Pattern:**
```bash
forge train llm --config base.yaml --set training.epochs=1 --set dataset.max_samples=100 --yes
```

**Why agents need this:** Avoids file I/O for simple parameter tweaks; enables single-command experimentation.

### 3. Global `--non-interactive` / `--batch` flag

Auto-accepts all `typer.confirm()` prompts. Skips interactive menus in `forge init` and `forge config`. Implies `--yes` behavior.

**Pattern:**
```bash
forge init my-project --template text/chat --non-interactive
forge train llm --config forge.yaml --non-interactive
```

**Why agents need this:** Any blocking prompt halts an agent's workflow.

---

## P1 — Medium Effort

### 4. Stdin config support (`--config -`)

Modify `load_config()` to detect `path="-"` and read from `sys.stdin`. Support both YAML and JSON input via `--config-format yaml|json`.

**Pattern:**
```bash
echo '{"task":{"type":"text/chat"}, "model":{"name":"TinyLlama/TinyLlama-1.1B-Chat-v1.0"}}' \
  | forge train llm --config - --config-format json --yes
```

**Why agents need this:** Agents can generate configs programmatically without temp files.

### 5. Structured error output

When `--json` is active, errors emit JSON instead of Rich panels:

```json
{"error": true, "code": 2, "type": "ConfigValidationError", "message": "training.epochs must be >= 1", "field": "training.epochs"}
```

Wrap command handlers with error-to-JSON conversion.

**Why agents need this:** Agents parse exit codes but need error details for recovery decisions.

### 6. Non-TTY progress (JSONL)

Detect `sys.stdout.isatty()` in `TrainingProgressDisplay`. When not a TTY (or `--json` active), emit JSONL progress lines:

```jsonl
{"event": "train_start", "total_steps": 500, "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"}
{"event": "train_step", "step": 50, "loss": 1.23, "lr": 0.0002, "epoch": 0.4}
{"event": "train_step", "step": 100, "loss": 0.89, "lr": 0.00018, "epoch": 0.8}
{"event": "train_end", "status": "success", "final_loss": 0.42, "duration_seconds": 312}
```

**Why agents need this:** Rich Live displays produce garbled output when piped.

### 7. `forge config schema` subcommand

Export Pydantic v2 JSON Schema via `.model_json_schema()`:

```bash
forge config schema                    # Full schema
forge config schema --section model    # Partial (model section only)
forge config validate forge.yaml       # Validate without training
```

**Why agents need this:** Agents can auto-generate valid configs from schema instead of guessing field names.

---

## P2 — Larger Efforts

### 8. Machine-readable `train_result.json`

Write structured result to output dir after every training run:

```json
{
  "status": "success",
  "run_id": "abc123",
  "model_path": "./output/tinyllama-alpaca",
  "metrics": {"train_loss": 0.42, "eval_loss": 0.51},
  "duration_seconds": 312,
  "config_hash": "sha256:...",
  "timestamp": "2026-03-14T12:00:00Z"
}
```

**Why agents need this:** Reliable result parsing without scraping stdout.

### 9. Idempotent runs with `--run-id`

```bash
forge train llm --config forge.yaml --run-id abc123 --resume-if-exists
```

If run already completed, return cached result. If partial, resume from checkpoint. If new, start fresh.

**Why agents need this:** Retry logic without duplicate training.

### 10. `forge status --json` command

Project health check combining config validity, last run status, available models, and GPU state:

```json
{
  "config_valid": true,
  "last_run": {"status": "success", "timestamp": "2026-03-14T12:00:00Z"},
  "models": ["./output/tinyllama-alpaca"],
  "gpu": {"name": "RTX 4090", "vram_gb": 24, "utilization": 0.0}
}
```

Like `git status` for ML projects.

**Why agents need this:** Pre-flight checks before issuing commands.

### 11. `forge meta` command

Introspect the Typer app tree and emit JSON with all commands, options, types, and defaults:

```bash
forge meta --json
```

```json
{
  "commands": {
    "train": {
      "subcommands": ["llm", "vision", "audio", "ml", "multimodal"],
      "options": {"--config": {"type": "path", "required": true}, "--yes": {"type": "bool"}}
    }
  }
}
```

**Why agents need this:** Dynamic tool discovery for MCP/function-calling integration.

---

## Reference: Patterns from Other CLIs

| CLI | Pattern | ForgeML Equivalent |
|-----|---------|-------------------|
| `gh` | `--json field1,field2 --jq '.[]'` | `--json` with optional field filtering |
| `kubectl` | `-o json`, `-o jsonpath` | `--json` flag |
| `terraform` | `-json` on plan/apply, `-auto-approve` | `--json` + `--non-interactive` |
| `docker` | `--format '{{json .}}'` | `--json` flag |
| `gh` | `--no-input` (non-interactive) | `--non-interactive` flag |
| `npm` | `--json` on all commands | Global `--json` flag |

---

## Implementation Order

Suggested implementation sequence based on impact and dependency:

1. **`--json` flag** (P0) — Foundation for all machine-readable output
2. **`--non-interactive`** (P0) — Unblocks agent automation immediately
3. **`--set key=value`** (P0) — Enables config tweaks without file I/O
4. **Non-TTY JSONL progress** (P1) — Makes piped output usable
5. **Structured errors** (P1) — Agents can handle failures gracefully
6. **`train_result.json`** (P2) — Reliable result parsing
7. **`forge config schema`** (P1) — Agent config generation
8. **`--config -` stdin** (P1) — Programmatic config injection
9. **`forge status --json`** (P2) — Pre-flight checks
10. **`forge meta`** (P2) — Dynamic discovery
11. **`--run-id`** (P2) — Idempotent runs
