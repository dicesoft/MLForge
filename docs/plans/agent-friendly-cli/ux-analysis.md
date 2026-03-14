# UX Analysis: Agent-Friendly CLI Improvements

## Executive Summary

ForgeML's CLI is built on Typer + Rich with a human-first philosophy: interactive prompts (beaupy selects, typer.confirm/prompt), Rich tables/panels/Live displays, and colored console output. The 11 proposed improvements add a machine-readable layer without degrading the human experience. This analysis evaluates each improvement for user interaction flows, consistency, discoverability, conflict resolution, progressive disclosure, and error UX.

---

## Current CLI Patterns (Baseline)

### Global flags in `app.py` callback
- `--version / -V` (eager, exits)
- `--verbose / -v` (count, stored in `callbacks.verbosity`)
- `--quiet` (bool, stored in `callbacks.quiet`)
- `--no-color` (bool, calls `set_no_color()`)

**Pattern**: Eager callbacks store state in module-level globals in `callbacks.py`. Console helpers in `console.py` read these globals. This is the pattern new global flags should follow.

### Per-command flags
- `--yes / -y` on train/data commands (skip confirmation prompts)
- `--quiet / -q` on train/data commands (suppress warnings)
- `--config / -c` on train/eval/predict/data commands
- `--log-file / -l` on train commands

### Interactive prompts (blocking for agents)
- `forge init`: 7 sequential prompts via beaupy.select + typer.prompt (`_prompt_template`, `_prompt_model_name`, `_prompt_dataset_path`, `_prompt_dataset_size`, `_prompt_num_classes`, `_prompt_val_split`, `_prompt_epochs`, `_prompt_backend`)
- `forge config`: Full TUI menu loop with beaupy.select for section/field navigation, typer.confirm for save/discard
- `train_llm`: Up to 3 typer.confirm calls (VRAM warning, CUDA mismatch, start training)
- `data prepare`: typer.confirm for large downloads

### Existing `--json` reference (`hardware.py`)
- Local `--json` flag on the command callback
- Uses `typer.echo(json_lib.dumps(data, indent=2))` for output
- Clean early-return pattern: if json, emit JSON and return; else show Rich table
- No structured error handling in JSON mode

### Output helpers (`console.py`)
- `success()`, `error()`, `warning()`, `info()` — all use Rich markup
- `TrainingProgressDisplay` — Rich Live table, no non-TTY fallback
- `error()` writes to stderr console, others to stdout console

---

## Per-Improvement Analysis

### 1. Global `--json` flag (P0)

#### User Interaction Flows

| User type | Without `--json` | With `--json` |
|-----------|-----------------|---------------|
| Human | Rich tables, colored output, progress bars | Raw JSON to stdout (still usable for debugging) |
| Agent | Unparseable Rich output, must scrape | Clean structured JSON, pipe to `jq` or parse directly |

#### Consistency

**Good**: Follows the `--no-color` / `--quiet` pattern — a global flag in `app.callback()` stored via eager callback in `callbacks.py`.

**Naming**: Use `--json` (not `--output-format json` or `-o json`). This matches `forge hardware --json`, `gh --json`, `npm --json`, `kubectl -o json`. Single flag, no value argument.

**Concern**: `forge hardware` already has a *local* `--json` flag. When the global `--json` is added, the local flag becomes redundant. Options:
1. **Recommended**: Keep the local flag for backwards compatibility but have it set the same global state. Both `forge hardware --json` and `forge --json hardware` should work identically.
2. Deprecate the local flag with a warning pointing to the global one.

#### Discoverability

- Appears in `forge --help` alongside `--verbose`, `--quiet`, `--no-color`
- Help text: `"Emit machine-readable JSON output instead of Rich formatting."`

#### Conflict Resolution

| Combination | Behavior |
|-------------|----------|
| `--json --verbose` | JSON output only; `--verbose` is silently ignored (JSON is inherently complete) |
| `--json --quiet` | JSON output only; `--quiet` is redundant but harmless |
| `--json --no-color` | JSON output only; `--no-color` is redundant but harmless |
| `--json` + Rich console.print | All `console.print`, `success()`, `info()`, `warning()` calls must be suppressed when `--json` is active; only the final JSON payload goes to stdout |

**Implementation note**: The `json_output(data: dict)` helper in `console.py` should:
1. Check if `--json` is active
2. Print `json.dumps(data, indent=2)` to stdout (not via Rich console)
3. Suppress all other output (redirect Rich console to `/dev/null` or a no-op)

Errors in `--json` mode should go to stderr as JSON (see improvement #5).

#### Progressive Disclosure

- Default behavior unchanged — humans see Rich output as before
- `--json` is opt-in, appears in `--help` but doesn't clutter the simple path
- **Good**: No new required arguments, no behavior changes to existing commands

#### Help Text Recommendation

```
--json    Emit machine-readable JSON output instead of Rich formatting.
          Suppresses tables, progress bars, and colored output.
          Errors are emitted as JSON to stderr.
```

---

### 2. `--set key=value` config overrides (P0)

#### User Interaction Flows

| User type | Without `--set` | With `--set` |
|-----------|----------------|--------------|
| Human | Edit forge.yaml manually or use `forge config` TUI | Quick one-off tweaks without opening editor |
| Agent | Write temp YAML file, point `--config` at it | Single-command parameter sweep, no file I/O |

#### Consistency

**Good**: Repeatable options are a standard Typer pattern (see `--models` in `eval gguf-compare`).

**Flag name**: `--set / -s`. The `-s` short form conflicts with `--strength / -s` in `data augment` but those are different command groups, so no actual conflict.

**Syntax**: `key=value` with dotted paths (`training.epochs=1`). This matches Helm (`--set`), Ansible (`-e`), and is intuitive.

#### Discoverability

- Appears on train/eval/predict command `--help`
- Help text: `"Override config values (repeatable). Format: section.key=value"`
- Example in help: `--set training.epochs=1 --set dataset.max_samples=100`

#### Conflict Resolution

| Scenario | Behavior |
|----------|----------|
| `--set` without `--config` | Apply overrides to default `forge.yaml` |
| `--set` with `--config` | Load config file, then apply overrides on top |
| Multiple `--set` for same key | Last one wins (standard behavior for repeatable options) |
| Invalid key path | Error: `"Unknown config path: training.epocs. Did you mean: training.epochs?"` |
| Invalid value type | Error: `"Invalid value for training.epochs: 'abc' (expected integer)"` |

#### Progressive Disclosure

- Does not change any existing behavior
- Power users discover it from `--help` or docs
- Agents use it extensively for parameter sweeps

#### Type Coercion

Values should be auto-coerced using the Pydantic model's field types:
- `training.epochs=1` -> int
- `training.learning_rate=0.001` -> float
- `lora.enabled=true` -> bool (accept true/false/yes/no/1/0)
- `lora.target_modules=q_proj,v_proj` -> list (split on comma)

**Recommendation**: Use the Pydantic model's JSON Schema to determine types for coercion. This ties directly into improvement #7 (`forge config schema`).

#### Help Text Recommendation

```
-s, --set TEXT  Override config values (repeatable).
                Format: section.key=value
                Examples: --set training.epochs=1
                          --set dataset.max_samples=100
                          --set lora.enabled=true
```

---

### 3. Global `--non-interactive` / `--batch` flag (P0)

#### User Interaction Flows

| User type | Without flag | With `--non-interactive` |
|-----------|-------------|------------------------|
| Human | Prompted for confirmations, gets to review before proceeding | Skips all prompts, useful for scripting/CI |
| Agent | Blocked at every `typer.confirm()` and `beaupy.select()` | Unblocked, fully automated execution |

#### Consistency

**Naming decision**: The proposal suggests `--non-interactive` / `--batch`. Current codebase uses:
- `--yes / -y` on individual commands (skip confirmation)
- `--no-interactive` on `forge init` (note: hyphen, not underscore)

**Recommendation**: Use `--non-interactive` (with double-hyphen, matching `forge init --no-interactive`). However, `forge init` currently uses `--no-interactive` — this should be unified to `--non-interactive` for consistency with the global flag.

**Important**: `--non-interactive` should imply `--yes`. But `--yes` should NOT imply `--non-interactive` (a user might want to skip the "Start training?" prompt but still see the interactive template picker in `forge init`).

#### Blocking Points Audit

Commands with interactive prompts that `--non-interactive` must handle:

| Command | Prompt | Default when non-interactive |
|---------|--------|------------------------------|
| `forge init` | `_prompt_template()` (beaupy.select) | Require `--template` flag or default to `text/chat` |
| `forge init` | `_prompt_model_name()` (typer.prompt) | Use template default model |
| `forge init` | `_prompt_dataset_path()` (typer.prompt) | Use template default dataset |
| `forge init` | `_prompt_dataset_size()` (typer.prompt) | Default: 1000 |
| `forge init` | `_prompt_num_classes()` (typer.prompt) | Default: 0 (all) |
| `forge init` | `_prompt_val_split()` (typer.prompt) | Default: 0.2 |
| `forge init` | `_prompt_epochs()` (typer.prompt) | Use template default |
| `forge init` | `_prompt_backend()` (beaupy.select) | Default: "auto" |
| `forge config` | Full TUI menu (beaupy.select loop) | Error: "forge config requires interactive mode. Use --set for programmatic changes." |
| `train llm` | VRAM warning confirm | Proceed (same as --yes) |
| `train llm` | CUDA mismatch confirm | Proceed (same as --yes) |
| `train llm` | "Start training?" confirm | Proceed (same as --yes) |
| `data prepare` | Large download confirm | Proceed (same as --yes) |

#### Conflict Resolution

| Combination | Behavior |
|-------------|----------|
| `--non-interactive` + `forge config` | Error and exit (TUI cannot run non-interactively). Suggest `--set` instead. |
| `--non-interactive` + `forge init` (no `--template`) | Use default `text/chat` template with all defaults |
| `--non-interactive` + `--yes` | Redundant but harmless |

#### Progressive Disclosure

- Humans never need this flag — default behavior is interactive
- CI/CD scripts and agents discover it from `--help`
- **Good**: Does not change any default behavior

#### Help Text Recommendation

```
--non-interactive    Disable all interactive prompts. Uses defaults or
                     requires explicit flags (e.g., --template for init).
                     Implies --yes for confirmation prompts.
```

---

### 4. Stdin config support (`--config -`) (P1)

#### User Interaction Flows

| User type | Without stdin | With `--config -` |
|-----------|--------------|-------------------|
| Human | Write YAML file, point `--config` at it | Rare use case, mostly for piping |
| Agent | Generate temp YAML, write to disk, pass path, clean up | Pipe config directly: `echo '...' | forge train llm --config -` |

#### Consistency

**Good**: `-` for stdin is a Unix convention (cat, curl, docker, etc.). Natural fit.

**Format detection**: `--config-format yaml|json` is needed because stdin has no file extension. Default to YAML (consistent with ForgeML's config format).

#### Conflict Resolution

| Combination | Behavior |
|-------------|----------|
| `--config - --set key=value` | Read stdin, apply overrides on top |
| `--config - --config-format json` | Parse stdin as JSON |
| `--config -` (no stdin data) | Timeout or error: "No data received on stdin" |
| `--config - --config forge.yaml` | Error: Typer prevents duplicate option values |

#### Progressive Disclosure

- Hidden from casual users — only visible in `--help` docs
- Agents discover it when they need programmatic config injection

#### Help Text Recommendation

```
-c, --config PATH    Path to training config YAML. Use '-' to read from
                     stdin (combine with --config-format for JSON input).
```

---

### 5. Structured error output (P1)

#### User Interaction Flows

| User type | Without structured errors | With structured errors (--json mode) |
|-----------|-------------------------|--------------------------------------|
| Human | Rich panels with colored error messages | N/A — only active when `--json` is set |
| Agent | Parse exit codes only, error message lost | JSON error on stderr with type, message, field |

#### Error Schema

```json
{
  "error": true,
  "code": 2,
  "type": "ConfigValidationError",
  "message": "training.epochs must be >= 1",
  "field": "training.epochs",
  "suggestions": ["Set training.epochs to a positive integer"]
}
```

**Exit codes** (current, preserve these):
| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Config/validation error |
| 3 | Backend error |
| 5 | CUDA requirement error |
| 6 | File/binary not found |
| 7 | Evaluation error |
| 9 | Export error |
| 11 | Data pipeline error |
| 12 | Search error |
| 14 | Serving error |

#### Consistency

**Good**: Errors always go to stderr (current `error()` already uses `_err_console` on stderr). In `--json` mode, structured errors go to stderr as JSON, structured results go to stdout as JSON. Clean separation.

#### Conflict Resolution

None significant. This only activates when `--json` is set.

#### Implementation Pattern

Wrap command handlers with a try/except at the top level that catches all exceptions and converts to JSON when `--json` is active:

```python
def json_error_handler(func):
    """Decorator: convert exceptions to JSON stderr output when --json is active."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except typer.Exit:
            raise  # Let Typer handle exit codes
        except Exception as exc:
            if callbacks.json_mode:
                emit_json_error(exc)
            raise
    return wrapper
```

#### Help Text

No separate flag needed — this is automatic behavior when `--json` is active.

---

### 6. Non-TTY progress (JSONL) (P1)

#### User Interaction Flows

| Context | Current behavior | With JSONL progress |
|---------|-----------------|---------------------|
| Terminal (TTY) | Rich Live table with spinner, ETA | Unchanged |
| Piped output | Garbled ANSI/cursor sequences | Clean JSONL lines |
| `--json` mode | Garbled output | JSONL progress events |

#### Consistency

**Good**: Detects `sys.stdout.isatty()` — standard Unix pattern. No new flags needed for the auto-detection path. When `--json` is explicitly set, always use JSONL regardless of TTY.

#### Implementation in `TrainingProgressDisplay`

The current `TrainingProgressDisplay` class in `console.py` uses Rich Live. Add a parallel code path:

```python
class TrainingProgressDisplay:
    def __init__(self, total_steps, total_epochs):
        self._json_mode = callbacks.json_mode or not sys.stdout.isatty()
        ...

    def start(self):
        if self._json_mode:
            self._emit_jsonl({"event": "train_start", ...})
        else:
            # existing Rich Live code
            ...
```

#### JSONL Event Schema

```jsonl
{"event": "train_start", "total_steps": 500, "model": "..."}
{"event": "train_step", "step": 50, "loss": 1.23, "lr": 0.0002, "epoch": 0.4}
{"event": "train_end", "status": "success", "final_loss": 0.42, "duration_seconds": 312}
```

**Key decision**: Should JSONL progress go to stdout or stderr?
- **Recommendation**: stderr. This keeps stdout clean for the final JSON result. Agents can read stderr for progress and stdout for the final result. This matches the convention used by `docker build` and `terraform apply`.

#### Help Text

No separate flag — automatic when piped or when `--json` is active.

---

### 7. `forge config schema` subcommand (P1)

#### User Interaction Flows

| User type | Use case |
|-----------|----------|
| Human | Discover available config fields, validate config before training |
| Agent | Auto-generate valid configs from JSON Schema, validate before submitting |

#### Discoverability

Currently `forge config` is a single command (the TUI editor). Adding `schema` and `validate` as subcommands requires converting `config` from a command to a command group.

**Breaking change concern**: `forge config` currently runs the TUI editor directly. Changing it to a group would require `forge config edit` for the TUI. This is a breaking change.

**Recommended approach**:
1. Convert `forge config` to a Typer group with `invoke_without_command=True`
2. When invoked without a subcommand, run the existing TUI editor (backwards compatible)
3. Add `forge config schema` and `forge config validate` as subcommands

#### Subcommands

```
forge config                         # TUI editor (backwards compatible)
forge config schema                  # Full JSON Schema to stdout
forge config schema --section model  # Partial schema
forge config validate forge.yaml     # Validate without training
forge config validate --json         # Validation result as JSON
```

#### Consistency

**Good**: `forge config schema` outputs JSON by default (it IS a schema, JSON is the natural format). No need for `--json` flag on this subcommand.

**Good**: `forge config validate` follows the pattern of `data validate` which already exists.

#### Help Text Recommendation

```
forge config schema    Export the ForgeML config JSON Schema.
                       Use --section to export a specific section only.

forge config validate  Validate a config file against the schema
                       without starting training.
```

---

### 8. Machine-readable `train_result.json` (P2)

#### User Interaction Flows

| User type | Current behavior | With `train_result.json` |
|-----------|-----------------|------------------------|
| Human | See results in terminal output | Also saved to file for later reference |
| Agent | Must scrape stdout for metrics | Read structured file from predictable path |

#### Consistency

**Good**: The output directory already contains model files. Adding `train_result.json` is natural.

**Naming**: `train_result.json` (not `result.json` — too generic, not `training_result.json` — too long).

#### File Location

`{output.dir}/train_result.json` — always written, regardless of `--json` flag. This is a persistent artifact, not an output mode.

#### Schema

```json
{
  "status": "success",
  "run_id": "abc123",
  "model_path": "./output/tinyllama-alpaca",
  "metrics": {"train_loss": 0.42, "eval_loss": 0.51},
  "duration_seconds": 312,
  "config_hash": "sha256:...",
  "timestamp": "2026-03-14T12:00:00Z",
  "backend": "unsloth",
  "task_type": "text/chat",
  "forgeml_version": "0.1.0"
}
```

#### Progressive Disclosure

- Always written, no opt-in needed
- Humans can ignore it; agents rely on it
- Zero impact on existing workflows

---

### 9. Idempotent runs with `--run-id` (P2)

#### User Interaction Flows

| User type | Use case |
|-----------|----------|
| Human | Resume interrupted training, reproducible experiments |
| Agent | Retry logic without duplicate training, deterministic pipelines |

#### Consistency

**Good**: `run_id` already exists internally in `train_llm` (generated as `uuid.uuid4().hex[:8]`). This improvement externalizes it.

**Flag placement**: On train commands only (not eval/predict — those are stateless).

#### Behavior Matrix

| State | `--run-id abc123` | `--run-id abc123 --resume-if-exists` |
|-------|-------------------|--------------------------------------|
| No prior run | Start fresh | Start fresh |
| Prior run completed | Error: "Run abc123 already completed" | Return cached result |
| Prior run partial | Error: "Run abc123 is incomplete" | Resume from checkpoint |

#### Conflict Resolution

| Combination | Behavior |
|-------------|----------|
| `--run-id` without `--resume-if-exists` | Strict mode — error if run exists |
| `--run-id` + `--resume-if-exists` + `--json` | Return cached JSON result if complete |

#### Help Text Recommendation

```
--run-id TEXT            Assign a unique run ID for idempotent execution.
--resume-if-exists       Resume or return cached result if run ID exists.
```

---

### 10. `forge status --json` command (P2)

#### User Interaction Flows

| User type | Use case |
|-----------|----------|
| Human | Quick project health check ("is my GPU free? did last run succeed?") |
| Agent | Pre-flight checks before issuing train commands |

#### Discoverability

**New top-level command**: `forge status`. Intuitive name (analogous to `git status`).

#### Output Structure

```json
{
  "config_valid": true,
  "config_path": "./forge.yaml",
  "config_errors": [],
  "last_run": {
    "status": "success",
    "run_id": "abc123",
    "timestamp": "2026-03-14T12:00:00Z",
    "model_path": "./output/tinyllama-alpaca"
  },
  "models": ["./output/tinyllama-alpaca"],
  "gpu": {
    "name": "RTX 4090",
    "vram_total_mb": 24576,
    "vram_available_mb": 24000,
    "utilization": 0.0
  },
  "forgeml_version": "0.1.0"
}
```

#### Rich output (default)

For humans, show a compact Rich panel:
```
ForgeML Project Status
  Config:    forge.yaml (valid)
  Last run:  success (abc123, 2h ago)
  Models:    1 model in ./output/
  GPU:       RTX 4090 (24 GB, idle)
```

#### Consistency

**Good**: Follows the `forge hardware` pattern — Rich table by default, JSON with `--json`.

#### Dependency on other improvements

- Depends on `train_result.json` (#8) for `last_run` data
- Uses `detect_hardware()` for GPU info (already exists)
- Uses `_validate_config()` from `config_cmd.py` for config validation

---

### 11. `forge meta` command (P2)

#### User Interaction Flows

| User type | Use case |
|-----------|----------|
| Human | Rarely used — explore available commands/options |
| Agent | Dynamic tool discovery for MCP/function-calling integration |

#### Discoverability

**New top-level command**: `forge meta`. Less intuitive than `forge status` — consider `forge introspect` or `forge commands` as alternatives. However, `meta` is concise and `forge meta --json` reads well.

#### Output Structure

```json
{
  "version": "0.1.0",
  "commands": {
    "train": {
      "help": "Train ML models.",
      "subcommands": {
        "llm": {
          "help": "Train an LLM using the specified configuration.",
          "options": {
            "--config": {"type": "path", "required": false, "default": "forge.yaml"},
            "--yes": {"type": "bool", "required": false, "default": false},
            "--quiet": {"type": "bool", "required": false, "default": false}
          }
        }
      }
    }
  },
  "global_options": {
    "--json": {"type": "bool"},
    "--verbose": {"type": "int", "count": true},
    "--quiet": {"type": "bool"},
    "--non-interactive": {"type": "bool"},
    "--no-color": {"type": "bool"}
  }
}
```

#### Consistency

**Good**: `forge meta --json` follows the global `--json` pattern.

**Note**: Without `--json`, show a human-readable tree of commands (similar to `--help` but more structured). Consider using Rich Tree for this.

#### Implementation

Walk the Typer app tree programmatically. Typer exposes commands via `app.registered_commands` and `app.registered_groups`. This is a read-only introspection — no side effects.

---

## Cross-Cutting Concerns

### Flag Interaction Matrix

| | `--json` | `--verbose` | `--quiet` | `--non-interactive` | `--yes` | `--no-color` |
|---|---------|------------|----------|-------------------|---------|-------------|
| `--json` | - | ignored | redundant | implied | implied | redundant |
| `--verbose` | ignored | - | conflict | compatible | compatible | compatible |
| `--quiet` | redundant | conflict | - | compatible | compatible | compatible |
| `--non-interactive` | compatible | compatible | compatible | - | implied | compatible |
| `--yes` | compatible | compatible | compatible | subset | - | compatible |
| `--no-color` | redundant | compatible | compatible | compatible | compatible | - |

**Conflict handling for `--verbose --quiet`**: Current behavior is undefined (both module globals get set). Recommendation: `--quiet` wins if both are set.

### Environment Variable Support

For CI/CD environments, support env vars as alternatives to flags:

| Flag | Env var |
|------|---------|
| `--json` | `FORGEML_JSON=1` |
| `--non-interactive` | `FORGEML_NON_INTERACTIVE=1` or `CI=true` |
| `--quiet` | `FORGEML_QUIET=1` (already exists) |
| `--no-color` | `NO_COLOR=1` (already supported) |

**Note**: `CI=true` is set automatically by GitHub Actions, GitLab CI, and most CI providers. Detecting `CI=true` and auto-enabling `--non-interactive` behavior is a powerful ergonomic win.

### Help Text Consistency

All new flags should follow the existing help text pattern:
- Short description (one line)
- No period at end (matching existing Typer help strings)
- Verb-first where possible

### Exit Code Consistency

All commands already use consistent exit codes (documented in improvement #5). New commands (`forge status`, `forge meta`, `forge config schema`) should use:
- 0: Success
- 1: General error
- 2: Validation/input error

---

## Suggested Test Plan

### Component / Render Tests

1. **`--json` output tests**
   - Verify `forge hardware --json` output is valid JSON (existing baseline)
   - Verify `forge train llm --json --yes` emits valid JSON result
   - Verify `forge eval llm --json` emits valid JSON metrics
   - Verify `--json` suppresses all Rich console output (no ANSI in stdout)
   - Verify `--json` errors go to stderr as valid JSON

2. **`--set` override tests**
   - Verify `--set training.epochs=5` overrides YAML value
   - Verify multiple `--set` flags are applied in order
   - Verify invalid paths produce helpful error messages
   - Verify type coercion works (string "1" -> int 1, "true" -> bool True)
   - Verify list coercion: `--set lora.target_modules=q_proj,v_proj`

3. **`--non-interactive` tests**
   - Verify `forge init myproj --non-interactive` creates project without prompts
   - Verify `forge init myproj --non-interactive --template text/dpo` uses specified template
   - Verify `forge config --non-interactive` errors with helpful message
   - Verify all `typer.confirm()` calls are bypassed

4. **`forge config schema` tests**
   - Verify output is valid JSON Schema (validate with jsonschema library)
   - Verify `--section model` returns only model section
   - Verify `forge config validate forge.yaml` reports no errors for valid config
   - Verify `forge config validate bad.yaml --json` emits structured errors

5. **Stdin config tests**
   - Verify `echo 'task: {type: text/chat}' | forge train llm --config - --yes` works
   - Verify `--config-format json` parses JSON input
   - Verify empty stdin produces error within timeout

6. **JSONL progress tests**
   - Verify piped output produces JSONL (not ANSI) when not a TTY
   - Verify each line is valid JSON
   - Verify `train_start`, `train_step`, `train_end` events appear in order

7. **`train_result.json` tests**
   - Verify file is created in output dir after successful training
   - Verify file contains all required fields
   - Verify file is valid JSON

8. **`forge status` tests**
   - Verify Rich output shows config validity, GPU info
   - Verify `--json` output is valid JSON
   - Verify handles missing forge.yaml gracefully

9. **`forge meta` tests**
   - Verify JSON output lists all registered commands
   - Verify options include type and default information
   - Verify output matches actual Typer app tree

### Integration / Interaction Tests

1. **Agent workflow simulation**: `forge init -> forge train -> forge eval -> forge convert` pipeline using only `--json`, `--non-interactive`, and `--set` flags
2. **CI pipeline simulation**: All commands with `CI=true` env var — verify no prompts block
3. **Error recovery**: Intentionally invalid config with `--json` — verify agent can parse error and fix
4. **Pipe chain**: `forge config schema | forge config validate --config -` — verify config round-trips through schema

---

## Implementation Priority Recommendation

The proposed implementation order in the proposal document is well-considered. One adjustment:

1. **`--json` flag** (P0) -- Foundation, everything depends on it
2. **`--non-interactive`** (P0) -- Unblocks agents immediately
3. **`--set key=value`** (P0) -- Enables config tweaks
4. **Structured errors** (P1) -- Should come before JSONL progress (errors are more critical than progress)
5. **Non-TTY JSONL progress** (P1) -- Builds on `--json` infrastructure
6. **`forge config schema`** (P1) -- Enables agent config generation
7. **`train_result.json`** (P2) -- Reliable result parsing
8. **`--config -` stdin** (P1) -- Nice-to-have, lower priority than schema
9. **`forge status --json`** (P2) -- Depends on train_result.json
10. **`forge meta`** (P2) -- Dynamic discovery (lowest urgency)
11. **`--run-id`** (P2) -- Most complex, least urgent

**Rationale for reordering**: Structured errors (#5) moved up because agents need error recovery before they need progress tracking. `train_result.json` (#8) moved up because `forge status` (#10) depends on it. `--config -` (#4 in original) moved down because `--set` covers most agent config needs.
