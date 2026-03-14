# Technical Architecture: Fix Verification Gaps

## F1 (High): GGUF Model Name Rejection in `forge train llm`

### Current State
- `_check_gguf_model_name()` exists in `src/forgeml/backends/base.py:122-142`
- Already called in all LLM backend `train()` methods: `trl.py:97`, `unsloth.py:91`, `torchtune_backend.py:191`, `axolotl.py:241`, `trl_rl.py:92/336/602`, `llava.py:81`
- Warning already exists in `init_cmd.py:415-421` during `forge init` model name prompt
- **Bug**: The check only fires *inside* `backend.train()`, which runs after config loading, backend resolution, dataset download, confirmation prompts, etc. Users waste time downloading data before the error appears.

### Fix
Move the GGUF check earlier in the CLI layer, immediately after config loading in `train_llm.py`.

**Files to modify:**
1. `src/forgeml/cli/train_llm.py:96-99` — Add GGUF check right after `cfg = load_config(config_path)`:
   ```python
   from forgeml.backends.base import _check_gguf_model_name
   try:
       _check_gguf_model_name(cfg.model.name)
   except BackendError as exc:
       error(str(exc))
       raise typer.Exit(code=2) from None
   ```
2. Consider also adding to `src/forgeml/config/models.py` `ModelConfig` as a field validator on `name`, but this would create a circular import (`models.py` importing from `backends.base`). Better to keep it in the CLI layer.

**Complexity:** Small
**Integration:** No model changes. CLI-only addition. Backend-level checks remain as safety net.

### Suggested Tests
- Unit test: `_check_gguf_model_name("TheBloke/Llama-2-7B-GGUF")` raises `BackendError`
- Unit test: `_check_gguf_model_name("meta-llama/Llama-2-7b-hf")` does NOT raise
- Integration test: `forge train llm` with GGUF model name exits with code 2 before dataset download

---

## F2 (Medium): `forge serve llamacpp` Missing Model Validation

### Current State — `forge chat` (working)
`src/forgeml/cli/chat.py:48-69` has comprehensive validation:
- Checks if path is a LoRA adapter directory (`adapter_config.json` exists) — lines 53-60
- Checks if path is a HF model directory (`config.json` exists) — lines 61-68
- Auto-detects backend (llamacpp vs ollama) based on file type

### Current State — `forge serve llamacpp` (broken)
`src/forgeml/cli/serve.py:51-54` only checks:
- `model_path.exists()` — that's it. No validation for:
  - LoRA adapter directories
  - HF model directories (should suggest `forge convert gguf`)
  - Non-GGUF files

### Current State — `forge serve ollama` (working)
`src/forgeml/cli/serve.py:153-184` has thorough validation:
- Checks `.gguf` extension (line 159)
- Checks LoRA adapter directories (lines 167-173)
- Checks HF model directories (lines 174-179)
- Catches generic directory case (lines 180-184)

### Fix
Add validation to `serve_llamacpp` matching the `serve_ollama` pattern.

**File to modify:** `src/forgeml/cli/serve.py:51-54`

Replace the simple `exists()` check with:
```python
model_path = Path(model)
if not model_path.exists():
    error(f"Model file not found: {model}")
    raise typer.Exit(code=6)

if model_path.is_dir():
    # Import helpers from ollama module (already used in serve_ollama)
    from forgeml.llamacpp.ollama import _is_hf_model_dir, _is_lora_adapter_dir
    if _is_lora_adapter_dir(model_path):
        error(
            f"'{model_path}' is a LoRA adapter directory.\n"
            "Merge the adapter with the base model first, then convert to GGUF:\n"
            "  forge convert gguf --model <merged_model_dir>"
        )
        raise typer.Exit(code=6)
    if _is_hf_model_dir(model_path):
        error(
            f"'{model_path}' is a HuggingFace model directory, not a GGUF file.\n"
            "Convert it first: forge convert gguf --model " + str(model_path)
        )
        raise typer.Exit(code=6)
    error(
        f"'{model_path}' is a directory, not a GGUF file.\n"
        "Provide a .gguf file path."
    )
    raise typer.Exit(code=6)

if model_path.is_file() and model_path.suffix.lower() != ".gguf":
    error(
        f"'{model_path}' is not a GGUF file (expected .gguf extension).\n"
        "Convert your model first: forge convert gguf --model <model_dir>"
    )
    raise typer.Exit(code=6)
```

**Complexity:** Small
**Integration:** Uses `_is_lora_adapter_dir` and `_is_hf_model_dir` from `src/forgeml/llamacpp/ollama.py` (already used in `serve_ollama`).

### Consider: Extract shared validation
Both `serve_ollama` and `serve_llamacpp` (and `chat`) need the same validation. Consider extracting a helper like `_validate_gguf_model_path(model_path)` to `src/forgeml/cli/_helpers.py`. However, for minimal change, duplicating the pattern in `serve_llamacpp` is acceptable.

### Suggested Tests
- Unit test: `serve_llamacpp` with a directory containing `adapter_config.json` exits with code 6 and mentions LoRA
- Unit test: `serve_llamacpp` with a directory containing `config.json` exits with code 6 and suggests convert
- Unit test: `serve_llamacpp` with a `.bin` file exits with code 6 and mentions GGUF

---

## F3 (Medium): Pipeline Runner Routes Shell Commands Through Forge

### Current State
`src/forgeml/pipeline/executor.py:33-56` — `_build_command()` always prepends the `forge` executable:
```python
forge = _find_forge_executable()
cmd_parts = step.command.strip().split()
cmd = [forge] + [_substitute(p) for p in cmd_parts]
```

This means a pipeline step like:
```yaml
steps:
  - name: preprocess
    command: "python scripts/preprocess.py"
```
becomes `forge python scripts/preprocess.py`, which fails.

### `PipelineStep` model
`src/forgeml/config/pipeline.py:8-19` — The `PipelineStep` model has no field to distinguish forge subcommands from shell commands.

### Fix
Add a `shell` boolean field to `PipelineStep` and update `_build_command()` to conditionally prepend forge.

**Files to modify:**

1. `src/forgeml/config/pipeline.py:8-19` — Add `shell: bool = False` field to `PipelineStep`:
   ```python
   class PipelineStep(BaseModel):
       name: str
       command: str
       args: list[str] = Field(default_factory=list)
       depends_on: list[str] = Field(default_factory=list)
       when: str | None = None
       env: dict[str, str] = Field(default_factory=dict)
       timeout: int | None = None
       shell: bool = False  # If True, run as shell command, not forge subcommand
   ```

2. `src/forgeml/pipeline/executor.py:33-56` — Update `_build_command()`:
   ```python
   def _build_command(step: PipelineStep, variables: dict[str, str]) -> list[str]:
       cmd_parts = step.command.strip().split()
       cmd_parts = [_substitute(p) for p in cmd_parts]

       if not step.shell:
           forge = _find_forge_executable()
           cmd = [forge] + cmd_parts
       else:
           cmd = cmd_parts

       for arg in step.args:
           cmd.append(_substitute(arg))
       return cmd
   ```

**Complexity:** Small-Medium
**Integration:** Pipeline config model change (backward compatible — default is `False`). Executor logic change. No impact on existing pipeline YAML files since `shell` defaults to `False`.

**Alternative approach:** Auto-detect by checking if `step.command` starts with a known forge subcommand (e.g., `train`, `eval`, `convert`, `serve`). However, explicit `shell: true` is more reliable and self-documenting.

### Suggested Tests
- Unit test: `_build_command()` with `shell=False` prepends forge executable
- Unit test: `_build_command()` with `shell=True` does NOT prepend forge executable
- Unit test: `_build_command()` with `shell=True` and variable substitution works
- Integration test: pipeline with `shell: true` step runs a Python script successfully

---

## F4 (Low): `forge eval llm --list-tasks` Requires `--model`

### Current State
`src/forgeml/cli/eval.py:17-83` — `model` is `typer.Option(...)` (required, no default). The `--list-tasks` check is at line 66, which runs before any model usage. But Typer enforces the required `--model` flag before the function body executes.

### Fix
Make `--model` optional with a default of empty string, and validate it's provided when not using `--list-tasks`.

**File to modify:** `src/forgeml/cli/eval.py:18-22`

Change:
```python
model: str = typer.Option(
    ...,
    "--model",
    "-m",
    help="Path to HuggingFace model directory or model name.",
),
```
To:
```python
model: str = typer.Option(
    "",
    "--model",
    "-m",
    help="Path to HuggingFace model directory or model name.",
),
```

Then add validation after the `list_tasks` block (around line 84):
```python
if not model:
    error("--model is required. Specify a model path or name.")
    raise typer.Exit(code=2)
```

**Complexity:** Small
**Integration:** CLI-only change. No model or backend changes.

### Suggested Tests
- CLI test: `forge eval llm --list-tasks` (without `--model`) succeeds
- CLI test: `forge eval llm --tasks arc_challenge` (without `--model`) shows error

---

## G2 (Medium): Tabular Templates Reference `./data/train.csv` But No Sample CSV Generated

### Current State
`src/forgeml/cli/init_cmd.py` already generates sample CSVs:
- Line 688-696: Generates CSVs for `tabular/classification`, `tabular/regression`, `tabular/timeseries`
- `_generate_iris_csv()` (line 79-104), `_generate_regression_csv()` (line 107-133), `_generate_timeseries_csv()` (line 136-156)

**Wait — this already works!** The CSV generation functions exist and are called at lines 688-696. Let me re-check the bug report context.

The issue might be that in `--no-interactive` mode or when `template` is provided directly, the code path still works (line 688 checks `template == "tabular/classification"` which would be set by `--template` flag).

**Actually, this is already implemented.** The code at lines 688-696 handles this. The gap may have been identified based on docs/templates referencing the path but the reviewer missing the code. Or the gap may refer to sample configs in `configs/templates/` not matching the generated file paths.

Let me verify: the tabular templates reference `./data/train.csv` as `dataset.path`, and `init_cmd.py` generates `data_dir / "train.csv"` where `data_dir = project_dir / "data"`. This matches.

**Conclusion:** G2 appears to be already fixed. The CSV generation code exists at `init_cmd.py:79-156` and is invoked at lines 688-696. If the verification report found a gap, it may be that the report was written before the fix was implemented, or there's a specific edge case (e.g., timeseries generates `timeseries.csv` at line 695, but the template may reference `train.csv`).

**Action needed:** Verify the tabular/timeseries template references `./data/timeseries.csv` (not `./data/train.csv`). If it references `train.csv`, either rename the generated file or update the template.

**Complexity:** Small (verification + possible template path fix)

---

## G3 (Low): No `pyproject.toml` Persisted After `forge init`

### Current State
- `src/forgeml/venv/manager.py:267-300` — `setup_project()` is called from `init_cmd.py:868-876`
- `pyproject.toml` is only written when `uv` is available (line 296-298): `if is_uv_available(): _write_project_pyproject(...)`
- When using `pip` fallback (line 301+), no `pyproject.toml` is written
- `init_cmd.py:889-890` conditionally displays `pyproject.toml` in project structure output

### Fix
Always write `pyproject.toml`, regardless of whether `uv` is available.

**File to modify:** `src/forgeml/venv/manager.py:296-300`

Move `_write_project_pyproject()` call outside the `if is_uv_available()` branch:
```python
_write_project_pyproject(project_dir, name, resolved_extras)

if is_uv_available():
    info("Using uv")
    info(f"Installing extras: {', '.join(resolved_extras)}")
    safe_run(["uv", "sync"], cwd=str(project_dir), timeout=600, capture=False)
else:
    # pip fallback...
```

**Complexity:** Small
**Integration:** The `_write_project_pyproject()` function (line 122-177) generates a valid `pyproject.toml` with forgeml dependency and optional CUDA index. This works standalone without `uv`.

Also update `init_cmd.py:889-890` to always show `pyproject.toml` in output (remove the `if .exists()` guard), since it will always be written.

### Suggested Tests
- Unit test: `setup_project()` with pip fallback still creates `pyproject.toml`
- Integration test: `forge init test-proj --template tabular/classification --no-interactive` creates `pyproject.toml`

---

## G4 (Low): `backend_config` Escape Hatch Only Used by Axolotl + torchtune

### Current State
- `ForgeConfig.backend_config` is `dict[str, Any]` (line 532 of `models.py`)
- **Axolotl** (`axolotl.py:146-154`): Consumes `deepspeed`, `fsdp`, `fsdp_config`, and passes remaining keys to axolotl config
- **torchtune** (`torchtune_backend.py:111-113`): Does `recipe_cfg.update(config.backend_config)`
- **TRL/Unsloth/trl_rl/others**: Do NOT read `backend_config` at all

### Fix
Add `backend_config` passthrough to remaining LLM backends. The pattern from torchtune is the simplest — pass keys through to `TrainingArguments` or model loading kwargs.

**Files to modify:**

1. `src/forgeml/backends/trl.py` — In `TRLSFTBackend.train()`, after building `TrainingArguments`, apply `backend_config` overrides:
   ```python
   # After TrainingArguments construction
   if config.backend_config:
       for key, val in config.backend_config.items():
           if hasattr(training_args, key):
               setattr(training_args, key, val)
   ```

2. `src/forgeml/backends/unsloth.py` — Same pattern in `UnslothBackend.train()`

3. `src/forgeml/backends/trl_rl.py` — In `TRLDPOBackend.train()`, `TRLKTOBackend.train()`, `TRLORPOBackend.train()`

**Complexity:** Small per backend, Medium total (5+ methods to update)
**Integration:** No config model changes. Each backend decides how to consume the dict. The `TrainingArguments` approach is safest — only sets attributes that exist.

**Note:** Vision/Audio/Tabular backends could also benefit but have lower urgency since `backend_config` is documented primarily for LLM workflows.

### Suggested Tests
- Unit test: TRL backend with `backend_config: {gradient_checkpointing: true}` applies the override
- Unit test: Unknown `backend_config` keys are logged as warnings, not silently dropped

---

## G5 (Low): `GatedRepoError` Not Caught Directly

### Current State
Gated repo errors are caught via string matching:
- `src/forgeml/data/loader.py:211`: `if "gated" in error_msg.lower() or "401" in error_msg or "403" in error_msg`
- `src/forgeml/data/vision_loader.py:105,721`: Same pattern

`huggingface_hub` exports `GatedRepoError` as a concrete exception class. Catching it directly is more reliable.

### Fix
Add `GatedRepoError` to the exception handling chain, keeping string matching as fallback for older `huggingface_hub` versions.

**Files to modify:**

1. `src/forgeml/data/loader.py:211` — Wrap with try/except for `GatedRepoError`:
   ```python
   try:
       from huggingface_hub.errors import GatedRepoError
   except ImportError:
       GatedRepoError = None

   # In the exception handler:
   except Exception as exc:
       if GatedRepoError and isinstance(exc, GatedRepoError):
           raise ConfigError(
               f"Access denied for dataset '{name}'. This is a gated dataset.\n"
               "Accept the license at: https://huggingface.co/{name}\n"
               "Then authenticate: huggingface-cli login"
           ) from exc
       # existing string matching fallback...
   ```

2. Same pattern in `src/forgeml/data/vision_loader.py:105` and `:721`

**Complexity:** Small
**Integration:** Lazy import of `GatedRepoError` with fallback — no new hard dependencies. String matching remains as fallback for older hub versions.

### Suggested Tests
- Unit test: Mock `GatedRepoError` raise, verify it's caught and produces the right error message
- Unit test: Verify string matching fallback still works when `GatedRepoError` import fails

---

## G6 (Low): `OptunaConfig` Has No `enabled` Field But Docs Reference It

### Current State
- `OptunaConfig` in `src/forgeml/config/models.py:414-463` uses `extra="forbid"` and has no `enabled` field
- Docs (`docs/Documentation.md:3293`, `CHANGELOG.md:217`) reference `optuna.enabled: true`
- CLI checks `if cfg.optuna is not None:` (e.g., `train_llm.py:275`) — presence of the section implies enablement
- A config YAML with `optuna: { enabled: true, n_trials: 20 }` would fail Pydantic validation due to `extra="forbid"`

### Fix
Add `enabled: bool = True` to `OptunaConfig`, and update CLI checks to also consider `enabled`.

**File to modify:** `src/forgeml/config/models.py:414-426`

```python
class OptunaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True  # NEW
    n_trials: int = 20
    direction: str = "minimize"
    # ... rest unchanged
```

**CLI layer update** — All 5 train commands check `cfg.optuna is not None`. Update to also check `enabled`:
- `src/forgeml/cli/train_llm.py:275`: `if cfg.optuna is not None and cfg.optuna.enabled:`
- `src/forgeml/cli/train_audio.py:194`: same
- `src/forgeml/cli/train_multimodal.py:256`: same
- `src/forgeml/cli/train_ml.py:94,167`: same
- `src/forgeml/cli/train_vision.py:413`: same

**Complexity:** Small
**Integration:** Backward compatible — `enabled` defaults to `True`, so existing configs with just `optuna:` section continue to work. Configs that set `enabled: false` will now be accepted (previously would fail validation).

### Suggested Tests
- Unit test: `OptunaConfig(enabled=True, n_trials=10)` validates
- Unit test: `OptunaConfig(enabled=False)` validates
- Unit test: Config YAML with `optuna: { enabled: true }` loads without error
- Integration test: `optuna: { enabled: false }` skips hyperparameter search

---

## Summary Table

| ID | Severity | Files to Modify | Complexity | Backward Compatible |
|----|----------|----------------|------------|---------------------|
| F1 | High | `cli/train_llm.py` | Small | Yes |
| F2 | Medium | `cli/serve.py` | Small | Yes |
| F3 | Medium | `config/pipeline.py`, `pipeline/executor.py` | Small-Medium | Yes (new field defaults to False) |
| F4 | Low | `cli/eval.py` | Small | Yes |
| G2 | Medium | Verify template paths (may already work) | Small | Yes |
| G3 | Low | `venv/manager.py`, `cli/init_cmd.py` | Small | Yes |
| G4 | Low | `backends/trl.py`, `backends/unsloth.py`, `backends/trl_rl.py` | Medium | Yes |
| G5 | Low | `data/loader.py`, `data/vision_loader.py` | Small | Yes |
| G6 | Low | `config/models.py`, 5 `cli/train_*.py` files | Small | Yes |

## Recommended Implementation Order

1. **F1** (High, Small) — Immediate value, prevents user confusion
2. **F2** (Medium, Small) — Copy pattern from `serve_ollama`
3. **F4** (Low, Small) — Simple default value change
4. **G6** (Low, Small) — Fixes doc/code mismatch
5. **F3** (Medium, Small-Medium) — New feature, needs pipeline config change
6. **G3** (Low, Small) — Move one function call
7. **G5** (Low, Small) — Better exception handling
8. **G2** (Medium, Small) — Verify existing code, possible template path fix
9. **G4** (Low, Medium) — Multiple backend files, needs careful testing
