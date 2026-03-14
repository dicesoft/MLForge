# Agent-Friendly CLI — Technical Architecture

## Overview

This document provides the technical architecture for all 11 agent-friendly CLI improvements proposed in `docs/agent-friendly-cli.md`. Each improvement is analyzed with exact file paths, implementation approach, data models, integration points, complexity estimate, and dependencies.

---

## Cross-Cutting Architecture Decisions

### Global State Propagation Pattern

The codebase already uses **module-level globals** in `src/forgeml/cli/callbacks.py` for `verbosity` and `quiet`. The `--json` and `--non-interactive` flags should follow this same pattern — not Typer context objects, not dependency injection — because:

1. Every existing CLI module already imports from `callbacks.py` or `console.py`
2. Module globals are the simplest propagation mechanism (no threading concerns in CLI)
3. The `--no-color` flag in `console.py` already uses this exact approach via `set_no_color()`

**Proposed state module**: Extend `src/forgeml/cli/callbacks.py` with two new globals:

```python
# In callbacks.py
json_mode: bool = False
non_interactive: bool = False
```

### JSON Output Helper

Add a `json_output()` helper to `src/forgeml/cli/console.py` that all commands use:

```python
def json_output(data: dict[str, Any], *, file: Any = None) -> None:
    """Emit JSON to stdout (or specified file), bypassing Rich."""
    import json as json_lib
    import sys
    target = file or sys.stdout
    target.write(json_lib.dumps(data, indent=2, default=str) + "\n")
    target.flush()
```

This centralizes JSON serialization, ensures consistent formatting, and handles `datetime`/`Path` via `default=str`.

---

## Improvement 1: Global `--json` Flag

**Priority**: P0 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/callbacks.py` | Add `json_mode` global + `json_callback()` function |
| `src/forgeml/cli/app.py` | Add `--json` option to `@app.callback()` |
| `src/forgeml/cli/console.py` | Add `json_output()` helper; modify `success()`, `error()`, `warning()`, `info()` to suppress when `json_mode` is True |
| `src/forgeml/cli/hardware.py` | Refactor to use global `json_mode` instead of local `--json` parameter |
| `src/forgeml/cli/train_llm.py` | Add JSON result output at end of training |
| `src/forgeml/cli/train_vision.py` | Same pattern |
| `src/forgeml/cli/train_audio.py` | Same pattern |
| `src/forgeml/cli/train_ml.py` | Same pattern |
| `src/forgeml/cli/train_multimodal.py` | Same pattern |
| `src/forgeml/cli/eval.py` | Add JSON output for eval results |
| `src/forgeml/cli/predict.py` (+ submodules) | Add JSON output for predictions |
| `src/forgeml/cli/data.py` | Add JSON output for `data prepare` |
| `src/forgeml/cli/convert.py` | Add JSON output for conversion results |
| `src/forgeml/cli/plugin.py` | Add JSON output for `plugin list` |

### Implementation Approach

**Step 1**: Add callback in `callbacks.py`:

```python
json_mode: bool = False

def json_callback(value: bool) -> None:
    global json_mode
    json_mode = value
```

**Step 2**: Add to root app callback in `app.py`:

```python
from forgeml.cli.callbacks import json_callback

@app.callback()
def main(
    # ... existing params ...
    json: bool = typer.Option(
        False,
        "--json",
        help="Output results as JSON (machine-readable).",
        callback=json_callback,
        is_eager=True,
    ),
) -> None: ...
```

**Step 3**: In each command, check `callbacks.json_mode` and emit structured output at the end. Example for `train_llm.py`:

```python
from forgeml.cli.callbacks import json_mode
from forgeml.cli.console import json_output

# At end of successful training:
if json_mode:
    json_output({
        "status": "success",
        "model_path": result.model_path,
        "metrics": result.metrics,
        "duration_seconds": result.duration_seconds,
        "run_id": result.run_id,
    })
```

**Step 4**: Modify `console.py` helpers to suppress Rich output when `json_mode` is True:

```python
def success(message: str) -> None:
    from forgeml.cli.callbacks import json_mode
    if json_mode:
        return  # Suppress Rich output in JSON mode
    console.print(f"[green]{_SYM_OK}[/green] {message}")
```

**Step 5**: Migrate `hardware.py` — remove local `--json` param, use `callbacks.json_mode` instead. This is a **breaking change** for `forge hardware --json` but aligns with the global pattern.

### Integration Points

- Root Typer callback (`app.py:23`) — flag registration
- `callbacks.py` — state storage
- `console.py` — output helper + Rich suppression
- Every command handler — JSON output at success/error points

### Data Models

No new Pydantic models. Each command defines its own JSON output dict inline. A `TypedDict` could be added later for schema enforcement, but is not needed for v1.

### Backward Compatibility

`forge hardware --json` currently works. Two migration options:
1. **Remove local `--json`** from `hardware_main()` — users use `forge --json hardware` instead. Breaking but consistent.
2. **Keep both** — local `--json` on hardware sets `callbacks.json_mode = True` as a side effect. Non-breaking but messy.

**Recommendation**: Option 1 (breaking). Document in changelog.

### Tests

- Unit: `json_callback()` sets `json_mode` correctly
- Unit: `json_output()` produces valid JSON to stdout
- Unit: `success()`/`error()` suppressed when `json_mode=True`
- Integration: `forge --json hardware` produces parseable JSON
- Integration: `forge --json train llm --config ... --yes` outputs JSON result

---

## Improvement 2: `--set key=value` Config Overrides

**Priority**: P0 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/config/loader.py` | Add `parse_set_overrides()` function |
| `src/forgeml/cli/train_llm.py` | Add `--set` option, wire into `load_config(overrides=...)` |
| `src/forgeml/cli/train_vision.py` | Same |
| `src/forgeml/cli/train_audio.py` | Same |
| `src/forgeml/cli/train_ml.py` | Same |
| `src/forgeml/cli/train_multimodal.py` | Same |
| `src/forgeml/cli/eval.py` | Same (for eval config overrides) |

### Implementation Approach

**Step 1**: Add `parse_set_overrides()` to `config/loader.py`:

```python
def parse_set_overrides(overrides: list[str]) -> dict[str, Any]:
    """Parse --set key=value pairs into a nested dict.

    Examples:
        ["training.epochs=1", "dataset.max_samples=100"]
        → {"training": {"epochs": 1}, "dataset": {"max_samples": 100}}

    Supports:
        - Dot-notation nesting: "training.epochs=1"
        - Auto type coercion: int, float, bool, null, string
        - Lists via comma: "lora.target_modules=q_proj,v_proj"
    """
    result: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Invalid --set format: '{item}'. Expected key=value.")
        key, value = item.split("=", 1)
        parts = key.strip().split(".")
        coerced = _coerce_value(value.strip())
        _set_nested(result, parts, coerced)
    return result


def _coerce_value(value: str) -> Any:
    """Auto-coerce string value to Python type."""
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.lower() in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    # Comma-separated list detection
    if "," in value:
        return [v.strip() for v in value.split(",")]
    return value


def _set_nested(d: dict, keys: list[str], value: Any) -> None:
    """Set a value in a nested dict using a list of keys."""
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    d[keys[-1]] = value
```

**Step 2**: Add `--set` to train commands (via Typer's `List[str]` option):

```python
def train_llm(
    # ... existing params ...
    set_overrides: list[str] | None = typer.Option(
        None,
        "--set",
        "-s",
        help="Override config values (e.g. --set training.epochs=1).",
    ),
) -> None:
    # ...
    overrides = None
    if set_overrides:
        from forgeml.config.loader import parse_set_overrides
        overrides = parse_set_overrides(set_overrides)

    cfg = load_config(config_path, overrides=overrides)
```

### Integration Points

- `load_config()` already has `overrides` parameter (`loader.py:37`) — `_deep_merge(merged, overrides)` at line 86 handles the merge
- Each train command handler — option parsing before `load_config()` call

### Data Models

No new models. `parse_set_overrides()` returns `dict[str, Any]` which is passed to the existing `overrides` parameter.

### Edge Cases

- `--set model.name=unsloth/Llama-3.2-3B` — slash in value is fine (split on first `=` only)
- `--set training.learning_rate=2e-4` — parsed as float correctly
- `--set lora.target_modules=q_proj,v_proj` — parsed as list `["q_proj", "v_proj"]`
- `--set backend_config.rope_scaling=dynamic` — works through `_deep_merge` into `backend_config` dict

### Tests

- Unit: `parse_set_overrides()` with various types (int, float, bool, null, string, list)
- Unit: `_coerce_value()` edge cases
- Unit: `_set_nested()` with deep nesting
- Integration: `forge train llm --config base.yaml --set training.epochs=1 --yes` applies override

---

## Improvement 3: Global `--non-interactive` / `--batch` Flag

**Priority**: P0 | **Complexity**: S

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/callbacks.py` | Add `non_interactive` global + callback |
| `src/forgeml/cli/app.py` | Add `--non-interactive` option to root callback |
| `src/forgeml/cli/train_llm.py` | Replace `typer.confirm()` calls with `_should_confirm()` check |
| `src/forgeml/cli/train_vision.py` | Same |
| `src/forgeml/cli/train_audio.py` | Same |
| `src/forgeml/cli/train_ml.py` | Same |
| `src/forgeml/cli/train_multimodal.py` | Same |
| `src/forgeml/cli/init_cmd.py` | Skip interactive prompts when `non_interactive` is True |
| `src/forgeml/cli/config_cmd.py` | Skip beaupy menus when `non_interactive` is True |

### Implementation Approach

**Step 1**: Add to `callbacks.py`:

```python
non_interactive: bool = False

def non_interactive_callback(value: bool) -> None:
    global non_interactive
    non_interactive = value
```

**Step 2**: Add to root callback in `app.py`:

```python
non_interactive: bool = typer.Option(
    False,
    "--non-interactive",
    "--batch",
    help="Disable all interactive prompts (implies --yes).",
    callback=non_interactive_callback,
    is_eager=True,
),
```

**Step 3**: In train commands, replace confirmation checks:

```python
from forgeml.cli.callbacks import non_interactive

# Before:
if not yes:
    proceed = typer.confirm("Start training?", default=True)
    if not proceed: ...

# After:
if not yes and not non_interactive:
    proceed = typer.confirm("Start training?", default=True)
    if not proceed: ...
```

**Step 4**: In `init_cmd.py`, the `--no-interactive` flag already exists (line 625). Wire it to also check `callbacks.non_interactive`:

```python
if not no_interactive and not callbacks.non_interactive and not template:
    # ... interactive prompts ...
```

**Step 5**: In `config_cmd.py`, add early exit when non-interactive:

```python
from forgeml.cli.callbacks import non_interactive as ni_mode
if ni_mode:
    error("Config editor requires interactive mode. Use --set overrides instead.")
    raise typer.Exit(code=1)
```

### Integration Points

- Root callback (`app.py:23`)
- All `typer.confirm()` calls across CLI (approximately 8 locations in train commands)
- `init_cmd.py` interactive prompts (lines 655-670)
- `config_cmd.py` beaupy-based editor (entire module is interactive)

### Tests

- Unit: `non_interactive_callback()` sets global
- Integration: `forge --non-interactive train llm --config forge.yaml` runs without prompts
- Integration: `forge --non-interactive init my-project --template text/chat` uses defaults

---

## Improvement 4: Stdin Config Support (`--config -`)

**Priority**: P1 | **Complexity**: S

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/config/loader.py` | Modify `load_config()` to handle `path="-"` |
| `src/forgeml/cli/train_llm.py` | Add `--config-format` option |
| (other train commands) | Same pattern |

### Implementation Approach

Modify `load_config()` to detect stdin:

```python
def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
    *,
    config_format: str = "yaml",
) -> ForgeConfig:
    config_path = Path(path) if str(path) != "-" else None

    if config_path is None:
        # Read from stdin
        import sys
        raw_text = sys.stdin.read()
        if config_format == "json":
            import json
            try:
                raw_data = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Invalid JSON from stdin: {exc}") from exc
        else:
            raw_data = yaml.safe_load(raw_text)
    else:
        # ... existing file-based loading ...
```

Add `--config-format` option to train commands:

```python
config_format: str = typer.Option(
    "yaml",
    "--config-format",
    help="Config format when reading from stdin (yaml or json).",
),
```

### Integration Points

- `loader.py:35` — `load_config()` function
- Train command handlers — `--config-format` option + pass-through

### Tests

- Unit: `load_config("-", ...)` reads from stdin (mock `sys.stdin`)
- Unit: JSON format parsing via `--config-format json`
- Integration: `echo '{...}' | forge train llm --config - --config-format json --yes`

---

## Improvement 5: Structured Error Output

**Priority**: P1 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/console.py` | Modify `error()` to emit JSON when `json_mode` |
| `src/forgeml/exceptions.py` | Add `error_code` attribute to exception classes |
| `src/forgeml/cli/_error_handler.py` | **New file** — error-to-JSON wrapper |

### Implementation Approach

Create an error handler decorator/context manager:

```python
# src/forgeml/cli/_error_handler.py
import json as json_lib
import sys
from forgeml.cli.callbacks import json_mode

def handle_errors(func):
    """Decorator that converts exceptions to JSON when --json is active."""
    import functools
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not json_mode:
            return func(*args, **kwargs)
        try:
            return func(*args, **kwargs)
        except SystemExit:
            raise  # Let Typer handle exit
        except ConfigError as exc:
            _emit_error(2, "ConfigValidationError", str(exc))
            raise SystemExit(2)
        except BackendError as exc:
            _emit_error(3, "BackendError", str(exc))
            raise SystemExit(3)
        except Exception as exc:
            _emit_error(1, type(exc).__name__, str(exc))
            raise SystemExit(1)
    return wrapper

def _emit_error(code: int, error_type: str, message: str) -> None:
    sys.stderr.write(json_lib.dumps({
        "error": True,
        "code": code,
        "type": error_type,
        "message": message,
    }, indent=2) + "\n")
```

Apply to command handlers:

```python
@handle_errors
def train_llm(...) -> None: ...
```

### Integration Points

- Wraps command handlers (decorating train_llm, eval_llm, etc.)
- Works with existing exit codes (2=config error, 3=backend error, 1=general)
- Depends on Improvement 1 (`json_mode` global)

### Dependencies

- **Requires**: Improvement 1 (Global `--json` flag)

### Tests

- Unit: `_emit_error()` produces valid JSON to stderr
- Unit: `@handle_errors` catches `ConfigError` and emits JSON
- Integration: `forge --json train llm --config bad.yaml` outputs JSON error

---

## Improvement 6: Non-TTY Progress (JSONL)

**Priority**: P1 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/console.py` | Modify `TrainingProgressDisplay` to detect TTY/json_mode |
| `src/forgeml/backends/rich_callback.py` | Update to use JSONL when appropriate |

### Implementation Approach

Modify `TrainingProgressDisplay` in `console.py` (line 231):

```python
class TrainingProgressDisplay:
    def __init__(self, total_steps: int, total_epochs: int) -> None:
        import sys
        from forgeml.cli.callbacks import json_mode
        self._json_mode = json_mode or not sys.stdout.isatty()
        # ... existing init ...

    def start(self) -> None:
        if self._json_mode:
            self._emit_jsonl({"event": "train_start",
                              "total_steps": self._total_steps,
                              "total_epochs": self._total_epochs})
            return
        # ... existing Rich Live start ...

    def update(self, step=None, epoch=None, loss=None, learning_rate=None) -> None:
        # ... existing state updates ...
        if self._json_mode:
            data = {"event": "train_step", "step": self._current_step}
            if loss is not None:
                data["loss"] = round(loss, 4)
            if learning_rate is not None:
                data["lr"] = learning_rate
            if epoch is not None:
                data["epoch"] = epoch
            self._emit_jsonl(data)
            return
        # ... existing Rich update ...

    def stop(self) -> None:
        if self._json_mode:
            self._emit_jsonl({"event": "train_end",
                              "final_step": self._current_step})
            return
        # ... existing Rich stop ...

    def _emit_jsonl(self, data: dict) -> None:
        import json as json_lib
        import sys
        sys.stdout.write(json_lib.dumps(data, default=str) + "\n")
        sys.stdout.flush()
```

### Integration Points

- `TrainingProgressDisplay` is used in backend callbacks via `rich_callback.py`
- The `_json_mode` detection happens at init time based on TTY + global flag
- JSONL lines go to stdout (one line per event), compatible with `jq` piping

### Dependencies

- **Requires**: Improvement 1 (for `json_mode` global; TTY detection works standalone)

### Tests

- Unit: `TrainingProgressDisplay` with `json_mode=True` emits JSONL to stdout
- Unit: Non-TTY detection works correctly
- Integration: `forge --json train llm ... | jq '.event'` produces parseable lines

---

## Improvement 7: `forge config schema` Subcommand

**Priority**: P1 | **Complexity**: S

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/config_cmd.py` | Convert from single command to Typer sub-app; add `schema` + `validate` subcommands |
| `src/forgeml/cli/app.py` | Change from `app.command("config")` to `app.add_typer(config_app)` |

### Implementation Approach

**Problem**: Currently `config` is registered as a single command (`app.command("config")(config_command)` at `app.py:84`). To add subcommands (`schema`, `validate`), it needs to become a Typer sub-app.

**Solution**: Convert `config_cmd.py` to use a Typer app:

```python
# config_cmd.py
config_app = typer.Typer(
    name="config",
    help="Manage ForgeML configuration.",
    no_args_is_help=False,
    invoke_without_command=True,
)

@config_app.callback(invoke_without_command=True)
def config_main(ctx: typer.Context, ...existing params...) -> None:
    """Interactive config editor (default behavior)."""
    if ctx.invoked_subcommand is None:
        # ... existing config_command logic ...
        pass

@config_app.command("schema")
def config_schema(
    section: str | None = typer.Option(None, "--section", "-s",
        help="Export schema for a specific section only."),
    output: str | None = typer.Option(None, "--output", "-o",
        help="Write schema to file."),
) -> None:
    """Export JSON Schema for ForgeML configuration."""
    from forgeml.config.models import ForgeConfig
    schema = ForgeConfig.model_json_schema()

    if section:
        # Extract section from $defs
        defs = schema.get("$defs", {})
        section_model_name = _SECTION_TO_MODEL.get(section)
        if section_model_name and section_model_name in defs:
            schema = defs[section_model_name]
        else:
            error(f"Unknown section: '{section}'")
            raise typer.Exit(code=2)

    import json as json_lib
    json_str = json_lib.dumps(schema, indent=2)

    if output:
        Path(output).write_text(json_str, encoding="utf-8")
        success(f"Schema written to {output}")
    else:
        typer.echo(json_str)

@config_app.command("validate")
def config_validate(
    config: str = typer.Argument(..., help="Path to config YAML to validate."),
) -> None:
    """Validate a config file without running training."""
    from forgeml.config.loader import load_config
    try:
        load_config(config)
        success(f"Config '{config}' is valid.")
    except ConfigError as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
```

Update `app.py`:

```python
# Before:
from forgeml.cli.config_cmd import config_command
app.command("config")(config_command)

# After:
from forgeml.cli.config_cmd import config_app
app.add_typer(config_app, name="config")
```

### Section-to-Model Mapping

```python
_SECTION_TO_MODEL = {
    "task": "TaskConfig",
    "model": "ModelConfig",
    "training": "TrainingConfig",
    "dataset": "DatasetConfig",
    "lora": "LoRAConfig",
    "output": "OutputConfig",
    "monitoring": "MonitoringConfig",
    "audio": "AudioConfig",
    "tabular": "TabularConfig",
    "multimodal": "MultimodalConfig",
    "optuna": "OptunaConfig",
    "evaluation": "EvaluationConfig",
    "publishing": "PublishingConfig",
    "export": "ExportConfig",
    "augmentation": "AugmentationConfig",
    "llamacpp": "LlamaCppConfig",
    "ollama": "OllamaConfig",
}
```

### Integration Points

- Pydantic v2's `.model_json_schema()` on `ForgeConfig` (returns full JSON Schema with `$defs`)
- `config_cmd.py` refactored from command to sub-app
- `app.py` registration changes from `app.command` to `app.add_typer`

### Breaking Change

`forge config --config forge.yaml` becomes `forge config edit --config forge.yaml` (or keep default via `invoke_without_command=True` callback, which preserves backward compatibility).

**Recommendation**: Use `invoke_without_command=True` on the callback so `forge config` still launches the editor. Subcommands (`schema`, `validate`) are additive.

### Tests

- Unit: `ForgeConfig.model_json_schema()` returns valid JSON Schema
- Unit: `--section model` extracts `ModelConfig` from `$defs`
- Integration: `forge config schema | python -c "import json,sys; json.load(sys.stdin)"`
- Integration: `forge config validate forge.yaml` exits 0 for valid, 2 for invalid

---

## Improvement 8: Machine-Readable `train_result.json`

**Priority**: P2 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/backends/result.py` | Add `to_dict()` and `save_json()` methods to `TrainResult` |
| `src/forgeml/cli/train_llm.py` | Call `result.save_json()` after training |
| `src/forgeml/cli/train_vision.py` | Same |
| `src/forgeml/cli/train_audio.py` | Same |
| `src/forgeml/cli/train_ml.py` | Same |
| `src/forgeml/cli/train_multimodal.py` | Same |

### Implementation Approach

Extend `TrainResult` dataclass (`result.py`):

```python
@dataclass
class TrainResult:
    model_path: str
    metrics: dict[str, float] = field(default_factory=dict)
    run_id: str = ""
    artifacts: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    checkpoint_path: str | None = None
    baseline_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        import hashlib
        from datetime import datetime, timezone
        return {
            "status": "success",
            "run_id": self.run_id,
            "model_path": self.model_path,
            "metrics": self.metrics,
            "baseline_metrics": self.baseline_metrics or None,
            "duration_seconds": round(self.duration_seconds, 2),
            "artifacts": self.artifacts,
            "checkpoint_path": self.checkpoint_path,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def save_json(self, output_dir: str | None = None) -> str:
        """Write train_result.json to output directory."""
        import json as json_lib
        from pathlib import Path
        target_dir = Path(output_dir or self.model_path)
        if target_dir.is_file():
            target_dir = target_dir.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        result_path = target_dir / "train_result.json"
        result_path.write_text(
            json_lib.dumps(self.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        return str(result_path)
```

In train commands, after training succeeds:

```python
# After: success(f"Model saved to: {result.model_path}")
result_path = result.save_json(cfg.output.dir)
info(f"Training result saved to: {result_path}")
```

### Integration Points

- `TrainResult` is returned by every backend's `train()` method
- `cfg.output.dir` is the resolved output directory (already a Path string)
- The JSON file lives alongside the model artifacts

### Tests

- Unit: `TrainResult.to_dict()` produces expected structure
- Unit: `TrainResult.save_json()` writes valid JSON file
- Integration: After training, `train_result.json` exists in output dir

---

## Improvement 9: Idempotent Runs with `--run-id`

**Priority**: P2 | **Complexity**: L

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/train_llm.py` | Add `--run-id` and `--resume-if-exists` options |
| `src/forgeml/backends/result.py` | Add `load_json()` class method |
| `src/forgeml/backends/base.py` | Pass `run_id` to backend `train()` (already supported) |
| (other train commands) | Same pattern |

### Implementation Approach

Currently, `train_llm.py` generates `run_id = uuid.uuid4().hex[:8]` at line 122. Modify to accept user-provided ID:

```python
def train_llm(
    # ... existing params ...
    run_id: str | None = typer.Option(
        None, "--run-id", help="Deterministic run identifier for idempotent runs."),
    resume_if_exists: bool = typer.Option(
        False, "--resume-if-exists", help="Resume or return cached result if run exists."),
) -> None:
    # ...
    if run_id is None:
        run_id = uuid.uuid4().hex[:8]

    # Check for existing result
    if resume_if_exists:
        result_path = Path(cfg.output.dir) / "train_result.json"
        if result_path.exists():
            existing = TrainResult.load_json(result_path)
            if existing and existing.run_id == run_id:
                if json_mode:
                    json_output(existing.to_dict())
                else:
                    success(f"Run '{run_id}' already completed. Model: {existing.model_path}")
                return
```

### Dependencies

- **Requires**: Improvement 8 (`train_result.json` — needed to detect completed runs)

### Complexity Justification: L

- Resume logic needs to handle partial runs (checkpoint detection + resume)
- Must integrate with each backend's checkpoint/resume mechanism
- Edge cases: run_id collision, corrupted result files, different configs with same run_id

### Tests

- Unit: `TrainResult.load_json()` roundtrip
- Integration: Run with `--run-id abc --resume-if-exists`, run again, verify cached return
- Integration: Partial run resume from checkpoint

---

## Improvement 10: `forge status --json` Command

**Priority**: P2 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/status.py` | **New file** — status command |
| `src/forgeml/cli/app.py` | Register `status_app` |

### Implementation Approach

```python
# src/forgeml/cli/status.py
import typer
from forgeml.cli.console import console, json_output

status_app = typer.Typer(name="status", help="Project health check.")

@status_app.callback(invoke_without_command=True)
def status_main() -> None:
    """Show project health: config validity, last run, models, GPU."""
    from forgeml.cli.callbacks import json_mode
    from pathlib import Path

    data = {}

    # Config validity
    config_path = Path("forge.yaml")
    if config_path.exists():
        try:
            from forgeml.config.loader import load_config
            load_config(config_path)
            data["config_valid"] = True
            data["config_errors"] = []
        except Exception as exc:
            data["config_valid"] = False
            data["config_errors"] = [str(exc)]
    else:
        data["config_valid"] = None
        data["config_errors"] = ["forge.yaml not found"]

    # Last run result
    output_dir = Path("./output")
    result_file = output_dir / "train_result.json"
    if result_file.exists():
        import json as json_lib
        data["last_run"] = json_lib.loads(result_file.read_text())
    else:
        data["last_run"] = None

    # Available models
    models = []
    if output_dir.exists():
        for p in output_dir.iterdir():
            if p.is_dir() and (p / "config.json").exists():
                models.append(str(p))
    data["models"] = models

    # GPU status
    try:
        from forgeml.hardware.detection import detect_hardware
        hw = detect_hardware()
        from forgeml.cli.hardware import _hardware_to_dict
        data["gpu"] = _hardware_to_dict(hw)
    except Exception:
        data["gpu"] = None

    if json_mode:
        json_output(data)
    else:
        # Rich table display
        from rich.table import Table
        # ... render as table ...
```

### Integration Points

- Imports from `hardware.py` for GPU info
- Reads `train_result.json` from Improvement 8
- `load_config()` for validation check
- Registered in `app.py` via `app.add_typer(status_app)`

### Dependencies

- **Benefits from**: Improvement 8 (`train_result.json` for last run status)
- Works without it (just shows `last_run: null`)

### Tests

- Unit: Status data collection with mocked filesystem
- Integration: `forge status --json` produces valid JSON
- Integration: `forge status` shows Rich table

---

## Improvement 11: `forge meta` Command

**Priority**: P2 | **Complexity**: M

### Files to Modify

| File | Changes |
|------|---------|
| `src/forgeml/cli/meta.py` | **New file** — meta introspection command |
| `src/forgeml/cli/app.py` | Register `meta_app` |

### Implementation Approach

Introspect the Typer app tree using Click's underlying command structure:

```python
# src/forgeml/cli/meta.py
import typer
from forgeml.cli.console import json_output

meta_app = typer.Typer(name="meta", help="CLI introspection for tool discovery.")

@meta_app.callback(invoke_without_command=True)
def meta_main(
    command: str | None = typer.Option(
        None, "--command", "-c", help="Show details for a specific command."),
) -> None:
    """Emit JSON describing all commands, options, types, and defaults."""
    from forgeml.cli.app import create_app
    import click

    app = create_app()
    # Typer wraps Click — get the underlying Click group
    click_app = typer.main.get_command(app)
    result = _introspect_group(click_app)

    if command:
        if command in result.get("commands", {}):
            result = {"command": command, **result["commands"][command]}
        else:
            typer.echo(f"Unknown command: {command}", err=True)
            raise typer.Exit(code=2)

    json_output(result)


def _introspect_group(group) -> dict:
    """Recursively introspect a Click Group."""
    import click
    result = {"commands": {}}

    if not isinstance(group, click.MultiCommand):
        return _introspect_command(group)

    for name in sorted(group.list_commands(None)):
        cmd = group.get_command(None, name)
        if isinstance(cmd, click.MultiCommand):
            result["commands"][name] = _introspect_group(cmd)
        else:
            result["commands"][name] = _introspect_command(cmd)

    return result


def _introspect_command(cmd) -> dict:
    """Extract options, arguments, and help from a Click command."""
    import click
    info = {"help": cmd.help or "", "options": {}, "arguments": {}}

    for param in cmd.params:
        param_info = {
            "type": str(param.type),
            "required": param.required,
            "default": param.default if param.default is not None else None,
        }
        if isinstance(param, click.Option):
            info["options"][param.name] = param_info
        elif isinstance(param, click.Argument):
            info["arguments"][param.name] = param_info

    return info
```

### Integration Points

- Uses Typer's internal `get_command()` to access Click command tree
- `create_app()` builds the full app tree (lazy imports all sub-apps)
- Output is always JSON (this command exists for machine consumption)

### Caveats

- `create_app()` imports all CLI modules — acceptable since `meta` is not performance-critical
- Click's `param.type` gives string representations (`STRING`, `INT`, etc.)
- Typer-specific metadata (like `rich_help_panel`) is lost in Click introspection

### Tests

- Unit: `_introspect_command()` on a simple Click command
- Integration: `forge meta` produces valid JSON with known command names
- Integration: `forge meta --command train` shows subcommands

---

## Dependency Graph

```
                    ┌───────────────────┐
                    │  1. --json flag    │
                    │  (FOUNDATION)      │
                    └─────┬─────┬───────┘
                          │     │
              ┌───────────┘     └──────────────┐
              ▼                                ▼
   ┌──────────────────┐             ┌──────────────────┐
   │  5. Structured   │             │  6. Non-TTY      │
   │     Errors       │             │     Progress     │
   └──────────────────┘             └──────────────────┘

   ┌──────────────────┐    ┌──────────────────┐
   │  2. --set k=v    │    │  3. --non-inter  │
   │  (independent)   │    │  (independent)   │
   └──────────────────┘    └──────────────────┘

   ┌──────────────────┐    ┌──────────────────┐
   │  4. --config -   │    │  7. config schema│
   │  (independent)   │    │  (independent)   │
   └──────────────────┘    └──────────────────┘

   ┌──────────────────┐
   │  8. train_result  │
   │     .json         │
   └─────────┬─────────┘
             │
             ▼
   ┌──────────────────┐    ┌──────────────────┐
   │  9. --run-id     │    │  10. forge status │
   │  (depends on 8)  │    │  (benefits from 8)│
   └──────────────────┘    └──────────────────┘

   ┌──────────────────┐
   │  11. forge meta  │
   │  (independent)   │
   └──────────────────┘
```

## Implementation Order (Recommended)

| Phase | Improvements | Rationale |
|-------|-------------|-----------|
| **Phase A** | 1 (`--json`), 3 (`--non-interactive`) | Foundation flags, zero dependencies |
| **Phase B** | 2 (`--set`), 4 (`--config -`), 7 (`config schema`) | Independent, high agent value |
| **Phase C** | 5 (structured errors), 6 (JSONL progress) | Depend on Phase A |
| **Phase D** | 8 (`train_result.json`), 11 (`forge meta`) | Independent P2 features |
| **Phase E** | 9 (`--run-id`), 10 (`forge status`) | Depend on Phase D |

## Complexity Summary

| # | Improvement | Complexity | Files Changed | New Files |
|---|------------|------------|---------------|-----------|
| 1 | `--json` flag | M | 14+ | 0 |
| 2 | `--set key=value` | M | 7 | 0 |
| 3 | `--non-interactive` | S | 9 | 0 |
| 4 | `--config -` | S | 3 | 0 |
| 5 | Structured errors | M | 3 | 1 |
| 6 | JSONL progress | M | 2 | 0 |
| 7 | `config schema` | S | 2 | 0 |
| 8 | `train_result.json` | M | 6 | 0 |
| 9 | `--run-id` | L | 6 | 0 |
| 10 | `forge status` | M | 2 | 1 |
| 11 | `forge meta` | M | 2 | 1 |

**Total**: ~56 file modifications, 3 new files.

## Testing Strategy

### Unit Tests (`tests/unit/cli/`)

- `test_json_output.py` — JSON helpers, callback state
- `test_set_overrides.py` — `parse_set_overrides()`, `_coerce_value()`, `_set_nested()`
- `test_config_schema.py` — JSON Schema export, section filtering
- `test_train_result.py` — `TrainResult.to_dict()`, `save_json()`, `load_json()`
- `test_meta_introspection.py` — Click command tree introspection
- `test_error_handler.py` — Error-to-JSON conversion

### Integration Tests (`tests/integration/cli/`)

- `test_json_flag_e2e.py` — End-to-end JSON output from key commands
- `test_non_interactive_e2e.py` — Commands complete without TTY
- `test_set_overrides_e2e.py` — Config overrides applied correctly
- `test_stdin_config_e2e.py` — Piped config support

### Test Utilities

Create `tests/conftest.py` fixtures:

```python
@pytest.fixture
def reset_cli_state():
    """Reset global CLI state between tests."""
    from forgeml.cli import callbacks
    callbacks.json_mode = False
    callbacks.non_interactive = False
    callbacks.verbosity = 0
    callbacks.quiet = False
    yield
    callbacks.json_mode = False
    callbacks.non_interactive = False
```
