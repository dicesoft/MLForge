# ForgeML — Latest Changes Summary & Manual Verification Checklist

## Summary of Latest Changes (feature/phase4-power-polish)

### Recent Commits (newest first)

1. **`e26251c` — eval_loss log_history fallback** — When `trainer.evaluate()` fails silently (exception swallowed), `eval_loss` is now extracted from `trainer.state.log_history`. Applied to TRL SFT, TRL DPO, and Unsloth backends.

2. **`aaed0f9` — thread val_dataset through Optuna** — `val_dataset` now flows from CLI → `_train_utils.py` → `optuna_runner.py` → `backend.train()`. Post-training evaluation always runs when val_dataset exists. Prevents silent eval→train metric fallback.

3. **`a78255f` — task-aware optuna search_space defaults + config remove** — Adding optuna via `forge config` pre-populates search_space with task-appropriate hyperparameters. Config menu gains section/field removal options.

4. **`05cdf7d` — smart config suggestions** — Config section editor shows task-aware default suggestions when adding new sections.

5. **`08426d5` — optuna metric cross-naming + search_space editor** — Metric aliasing (eval_* ↔ val_*), interactive search_space parameter builder, early optuna import check in `forge train ml`.

6. **`2bec54e` — LLaVA 4-bit + multimodal loader fix** — Quantization error handling for LLaVA, multimodal loader dict normalization.

7. **`d44665d` — validation splits, sparklines, eval JSON** — `val_split`/`test_split` in DatasetConfig, expanded Rich sparklines (entropy, grad_norm, LR), `--output` JSON export for all eval commands.

8. **`061433b` — GGUF DLL extraction, config UX, doc walkthroughs** — CUDA DLL extraction fix, field picker UX, 9 expanded documentation files.

9. **`d38d5d1` — sentencepiece dep, progress bars, LoRA merge CPU fallback** — Rich model-loading progress bars, sentencepiece dependency, LoRA merge auto-fallback to CPU on OOM.

10. **`9ab2275` — auto-merge LoRA in GGUF + config refinement** — `--auto-merge` flag for `forge convert gguf`, standalone `forge convert merge-lora`, config field picker.

---

## Exhaustive Manual Verification Checklist

### Legend
- **[SMOKE]** = Quick sanity check (< 1 min)
- **[FUNC]** = Functional test (1-5 min)
- **[E2E]** = End-to-end workflow (5+ min, may need GPU)

---

### 1. Project Initialization (`forge init`)

- [ ] **[SMOKE]** `forge init test-project` — creates directory with forge.yaml, pyproject.toml
- [ ] **[FUNC]** `forge init test-chat --template text/chat` — generates chat config with correct task type, model, dataset
- [ ] **[FUNC]** `forge init test-code --template text/code` — code template uses Qwen2.5-Coder-1.5B
- [ ] **[FUNC]** `forge init test-ner --template text/ner` — NER template generates valid config
- [ ] **[FUNC]** `forge init test-summ --template text/summarization` — summarization template
- [ ] **[FUNC]** `forge init test-trans --template text/translation` — translation template
- [ ] **[FUNC]** `forge init test-qa --template text/qa` — QA template
- [ ] **[FUNC]** `forge init test-vision --template vision/classification` — vision config with val_split, num_classes prompts
- [ ] **[FUNC]** `forge init test-detect --template vision/object_detection` — detection template
- [ ] **[FUNC]** `forge init test-diffusion --template vision/generation` — diffusion template
- [ ] **[FUNC]** `forge init test-asr --template audio/asr` — Whisper ASR template
- [ ] **[FUNC]** `forge init test-audiocls --template audio/classification` — audio classification template
- [ ] **[FUNC]** `forge init test-vlm --template multimodal/vlm` — LLaVA VLM template
- [ ] **[FUNC]** `forge init test-tabcls --template tabular/classification` — generates sample CSV data
- [ ] **[FUNC]** `forge init test-tabreg --template tabular/regression` — regression CSV data
- [ ] **[FUNC]** `forge init test-ts --template tabular/timeseries` — timeseries CSV data
- [ ] **[FUNC]** `forge init test-sample --template tinyllama-alpaca` — sample template prompts for dataset size, epochs, backend
- [ ] **[FUNC]** `forge init --no-interactive test-noask` — skips all interactive prompts
- [ ] **[SMOKE]** GGUF model name warning — entering a GGUF repo name in init shows warning
- [ ] **[FUNC]** uv-first setup — verify `uv sync` runs when uv is available; falls back to venv+pip otherwise
- [ ] **[FUNC]** Editable install detection — scaffolded project inherits local ForgeML checkout via `[tool.uv.sources]`

### 2. Interactive Config Editor (`forge config`)

- [ ] **[FUNC]** `forge config` — opens interactive editor, shows main menu with all sections
- [ ] **[FUNC]** Section navigation — pick a section, see field picker with current values
- [ ] **[FUNC]** ESC-to-go-back — ESC in field editor returns to section menu, ESC in main menu prompts "Discard?"
- [ ] **[FUNC]** Edit string field — change model.name, verify saved to YAML
- [ ] **[FUNC]** Edit numeric field — change training.epochs, verify validation (positive number)
- [ ] **[FUNC]** Edit boolean field — toggle lora.enabled
- [ ] **[FUNC]** Edit choice field — change training.lr_scheduler, verify choice list shown with `(current)` marker
- [ ] **[FUNC]** Add optional section — add `evaluation` section, verify task presets offered
- [ ] **[FUNC]** Add optuna section — verify task-aware search_space defaults pre-populated
- [ ] **[FUNC]** Optuna search_space editor — add float param (learning_rate), int param (epochs), categorical param (lr_scheduler)
- [ ] **[FUNC]** Optuna metric picker — verify ML metrics shown for tabular tasks, LLM metrics for text tasks
- [ ] **[FUNC]** Remove section — verify `- Remove {section}` option removes section from YAML
- [ ] **[FUNC]** Remove field — verify `Remove a field` option within a section unsets individual field
- [ ] **[FUNC]** Evaluation tasks editor — multi-select from preset benchmarks + custom entry
- [ ] **[FUNC]** `forge config --section training` — jumps directly to training section
- [ ] **[FUNC]** Smart suggestions — adding new section shows task-aware suggested values
- [ ] **[FUNC]** Pydantic validation — introduce invalid value, verify error displayed and save prevented
- [ ] **[FUNC]** Config summary panel — verify task, model, dataset, backend, epochs, batch_size, LR, LoRA rank shown

### 3. Training — LLM (`forge train llm`)

- [ ] **[E2E]** Basic SFT training — `forge train llm -c forge.yaml -y` with TinyLlama + Alpaca
- [ ] **[E2E]** DPO training — config with `method: dpo` and preference dataset
- [ ] **[E2E]** Unsloth backend — `backend: unsloth` with GPU available
- [ ] **[E2E]** TRL backend — `backend: trl` explicit selection
- [ ] **[E2E]** Torchtune backend — `backend: torchtune`
- [ ] **[E2E]** Axolotl backend — `backend: axolotl`
- [ ] **[E2E]** Auto backend selection — `backend: auto` picks highest-priority available
- [ ] **[FUNC]** `--baseline` flag — shows pre/post-training eval comparison table (green=improvement, red=degradation)
- [ ] **[FUNC]** `--quiet` flag — suppresses warnings
- [ ] **[FUNC]** `--yes` flag — skips large dataset confirmation
- [ ] **[FUNC]** `--log-file` flag — saves JSONL training log
- [ ] **[FUNC]** `--tensorboard-auto` flag — launches TensorBoard automatically
- [ ] **[FUNC]** Rich progress UI — sparklines for loss, entropy, grad_norm, LR
- [ ] **[FUNC]** Training summary panel — shows run ID, duration, loss trend with % change
- [ ] **[FUNC]** Hardware monitor — real-time GPU%, VRAM, CPU%, RAM sparklines during training
- [ ] **[FUNC]** VRAM estimation — shows estimate before training, warns if exceeds GPU
- [ ] **[FUNC]** 4-bit quantization — bitsandbytes quantization with `quantization: 4bit`
- [ ] **[FUNC]** LoRA training — `lora.enabled: true` with target module auto-detection
- [ ] **[FUNC]** GPT-2 LoRA targets — uses `c_attn`, `c_proj` instead of `q_proj`, `v_proj`
- [ ] **[FUNC]** Validation split — `val_split: 0.1` shows split counts, runs eval during training
- [ ] **[FUNC]** eval_strategy — `eval_strategy: epoch` logs eval_loss in progress bar
- [ ] **[FUNC]** Streaming dataset — `streaming: true` with `max_samples`
- [ ] **[FUNC]** Dataset size check — large dataset (>1GB) prompts for confirmation
- [ ] **[FUNC]** `backend_config` escape hatch — arbitrary backend-specific options passed through
- [ ] **[FUNC]** GGUF model rejection — GGUF repo name errors with suggestion to use base model

### 4. Training — Vision (`forge train vision`)

- [ ] **[E2E]** Vision classification — ViT + HuggingFace dataset
- [ ] **[FUNC]** `--baseline` — pre/post-training accuracy comparison
- [ ] **[FUNC]** `--temp-data` — extract HF datasets to temp dir
- [ ] **[FUNC]** val_split / test_split — stratified splits with class balance
- [ ] **[FUNC]** num_classes — limits classes (random selection with seed)
- [ ] **[FUNC]** min_per_class — minimum samples per class in streaming mode
- [ ] **[FUNC]** Source image dimensions — displays avg/min/max resolution stats
- [ ] **[FUNC]** Model input info — logs expected input dimensions and transforms
- [ ] **[FUNC]** ImageFolder extraction — HF datasets extracted to class subdirectories
- [ ] **[FUNC]** Dataset metadata — shows total sample count and class count from HF

### 5. Training — Audio (`forge train audio`)

- [ ] **[E2E]** Whisper ASR training — fine-tune Whisper on ASR dataset
- [ ] **[E2E]** Audio classification — classify audio events/scenes
- [ ] **[FUNC]** `--baseline` flag — pre/post WER comparison
- [ ] **[FUNC]** 16kHz resampling — audio resampled automatically
- [ ] **[FUNC]** Dataset size check — large audio datasets prompt confirmation

### 6. Training — Multimodal (`forge train multimodal`)

- [ ] **[E2E]** LLaVA VLM training — image-text fine-tuning
- [ ] **[FUNC]** 4-bit quantization error handling — LLaVA with quantization
- [ ] **[FUNC]** HF messages format — datasets with `messages` column (role/content structure)
- [ ] **[FUNC]** `images` (plural) column support
- [ ] **[FUNC]** Dataset size check — large multimodal datasets prompt confirmation

### 7. Training — Classical ML (`forge train ml`)

- [ ] **[E2E]** sklearn RandomForest classification — train on tabular CSV
- [ ] **[E2E]** XGBoost regression — GPU-accelerated gradient boosting
- [ ] **[E2E]** LightGBM — histogram-based boosting
- [ ] **[E2E]** CatBoost — native categorical feature handling
- [ ] **[E2E]** Prophet timeseries — forecasting with seasonality
- [ ] **[FUNC]** Cross-validation — `cv_folds` setting
- [ ] **[FUNC]** Missing value imputation — `missing_strategy` config
- [ ] **[FUNC]** Early optuna import check — fails fast before data loading if optuna missing

### 8. Optuna Hyperparameter Search

- [ ] **[E2E]** LLM + Optuna — `optuna.enabled: true` with eval_loss metric and val_split
- [ ] **[E2E]** ML + Optuna — tabular training with val_accuracy metric
- [ ] **[FUNC]** eval_loss captured from log_history — when trainer.evaluate() fails silently
- [ ] **[FUNC]** Metric cross-naming — `eval_accuracy` resolves to `val_accuracy` for ML, `val_loss` resolves to `eval_loss` for LLM
- [ ] **[FUNC]** TPE sampler — default sampler works
- [ ] **[FUNC]** Random sampler — `sampler: random` works
- [ ] **[FUNC]** Grid sampler — `sampler: grid` with categorical-only params
- [ ] **[FUNC]** Median pruner — trials below median pruned
- [ ] **[FUNC]** Hyperband pruner — aggressive pruning
- [ ] **[FUNC]** Search space types — float (with log), int, categorical all work
- [ ] **[FUNC]** Warning without val_dataset — warns when optimizing eval metric without validation data
- [ ] **[FUNC]** Best params reported — search result shows best params, value, trial counts

### 9. Prediction (`forge predict`)

- [ ] **[FUNC]** `forge predict llm --prompt "Hello" --model ./output/final` — text generation
- [ ] **[FUNC]** `forge predict vision ./images/ --model ./output/final` — image classification with top-k
- [ ] **[FUNC]** `forge predict audio ./audio.wav --model ./output/final` — ASR transcription or classification
- [ ] **[FUNC]** `forge predict ml ./data.csv --model ./output/` — tabular prediction
- [ ] **[FUNC]** `forge predict multimodal ./image.jpg --prompt "Describe" --model ./output/final` — VLM inference
- [ ] **[FUNC]** `--output` flag — JSON, JSONL, CSV, TXT output formats all work
- [ ] **[FUNC]** `--format` flag — table, json, csv rendering
- [ ] **[FUNC]** Latest model auto-detection — `find_latest_model_dir()` picks most recent run

### 10. Evaluation (`forge eval`)

- [ ] **[E2E]** `forge eval llm --model <model> --tasks arc_easy` — lm-eval-harness benchmark
- [ ] **[FUNC]** `forge eval llm --list-tasks` — grouped tasks with subtask counts and popular benchmarks header
- [ ] **[FUNC]** `forge eval llm --output results.json` — JSON export
- [ ] **[FUNC]** `forge eval gguf-perplexity --model model.gguf` — GGUF perplexity measurement
- [ ] **[FUNC]** `forge eval gguf-compare --models a.gguf --models b.gguf` — multi-model comparison
- [ ] **[FUNC]** `forge eval gguf-benchmark --model model.gguf` — speed benchmark
- [ ] **[FUNC]** `forge eval audio --model ./output/final` — WER/CER evaluation
- [ ] **[FUNC]** `forge eval ml --model ./output/ --test-data test.csv` — accuracy/F1/RMSE/R²
- [ ] **[FUNC]** Adapter-only detection — PEFT adapter dirs auto-construct `peft=` model_args for lm-eval
- [ ] **[FUNC]** `--output` on all eval commands — JSON export works

### 11. Model Conversion (`forge convert`)

- [ ] **[E2E]** `forge convert gguf --model ./output/final` — HF→GGUF conversion
- [ ] **[FUNC]** `forge convert gguf --auto-merge` — auto-merges LoRA adapter before conversion
- [ ] **[FUNC]** `forge convert gguf --keep-merged` — retains merged directory
- [ ] **[FUNC]** `forge convert gguf --gpu-backend cpu` — forces CPU backend
- [ ] **[FUNC]** `forge convert gguf --gpu-backend cuda` — uses CUDA when available
- [ ] **[FUNC]** `forge convert gguf --install-llamacpp` — downloads llama.cpp binaries
- [ ] **[FUNC]** CUDA DLL extraction — Windows CUDA quantization works (cublas64, cudart64, ggml-cuda DLLs extracted)
- [ ] **[FUNC]** Adapter-only directory detection — errors early with merge instructions
- [ ] **[FUNC]** `forge convert quantize --input model.gguf --quant q4_k_m` — GGUF quantization
- [ ] **[FUNC]** `forge convert gguf-vision --model ./vlm/` — VLM GGUF conversion
- [ ] **[FUNC]** `forge convert onnx --model ./output/final` — ONNX export
- [ ] **[FUNC]** `forge convert onnx --quantize` — dynamic quantization
- [ ] **[FUNC]** `forge convert coreml --model ./output/final` — CoreML export (macOS only)
- [ ] **[FUNC]** `forge convert tflite --model ./output/final` — TFLite export
- [ ] **[FUNC]** `forge convert tflite --quantize int8` — post-training quantization
- [ ] **[FUNC]** `forge convert merge-lora --adapter ./output/final` — standalone LoRA merge
- [ ] **[FUNC]** LoRA merge CPU fallback — auto-retries on CPU when GPU OOM
- [ ] **[FUNC]** Pre-flight binary verification — `verify_binary_runnable()` catches missing DLLs
- [ ] **[FUNC]** GGUF convert script auto-download — script downloaded on-demand for existing installs
- [ ] **[FUNC]** `sys.executable` for converter — uses active venv Python, not bare `python`

### 12. Serving (`forge serve`)

- [ ] **[FUNC]** `forge serve llamacpp --model model.gguf` — starts llama.cpp server
- [ ] **[FUNC]** Auto-resolve managed binary — finds installed binary automatically
- [ ] **[FUNC]** `--install-llamacpp` tip — shown on "not found" errors
- [ ] **[FUNC]** `forge serve ollama --model model.gguf --name mymodel` — creates Ollama model
- [ ] **[FUNC]** Ollama template detection — checks parent directory for GGUF files
- [ ] **[FUNC]** Ollama template warning — lists available templates
- [ ] **[FUNC]** Serve model validation — rejects LoRA adapters, HF dirs, non-GGUF files with actionable errors
- [ ] **[FUNC]** `forge serve vllm --model <hf_model>` — vLLM serving (Linux only)
- [ ] **[FUNC]** `forge serve gradio --model ./output/final` — auto-generated web demo
- [ ] **[FUNC]** Gradio task auto-detection — 7 task-specific interfaces

### 13. Chat (`forge chat`)

- [ ] **[FUNC]** `forge chat --model model.gguf` — interactive chat with llama.cpp
- [ ] **[FUNC]** `forge chat --model mymodel --backend ollama` — Ollama chat
- [ ] **[FUNC]** `--system` flag — custom system prompt
- [ ] **[FUNC]** `/exit`, `/quit` — ends conversation
- [ ] **[FUNC]** `/clear` — clears history
- [ ] **[FUNC]** `/system <prompt>` — changes system prompt mid-session
- [ ] **[FUNC]** Chat model validation — rejects LoRA adapter dirs and HF model dirs with guidance

### 14. Data Management (`forge data`)

- [ ] **[FUNC]** `forge data prepare -c forge.yaml` — downloads and validates dataset without training
- [ ] **[FUNC]** `forge data prepare --yes` — skips large download prompts
- [ ] **[FUNC]** `forge data augment --input ./images/ --methods horizontal_flip,rotate` — vision augmentation
- [ ] **[FUNC]** Audio augmentation — `--methods add_noise,pitch_shift`
- [ ] **[FUNC]** Text augmentation — `--methods synonym_replacement`
- [ ] **[FUNC]** `--strength` and `--probability` parameters work
- [ ] **[FUNC]** `forge data version "Initial data" --init` — DVC initialization + versioning
- [ ] **[FUNC]** `forge data version "Update" --push` — push to DVC remote
- [ ] **[FUNC]** `forge data validate -c forge.yaml` — format checking, null detection
- [ ] **[FUNC]** Cleanlab validation — `--features` flag for label issue, duplicate, outlier detection

### 15. Pipeline Runner (`forge run`)

- [ ] **[FUNC]** `forge run pipeline pipeline.yaml` — executes DAG steps in topological order
- [ ] **[FUNC]** `--dry-run` — shows execution plan without running
- [ ] **[FUNC]** `--resume` — resumes from last checkpoint, skips completed steps
- [ ] **[FUNC]** `--step train` — runs single step by name
- [ ] **[FUNC]** Circular dependency detection — errors on cycles
- [ ] **[FUNC]** Variable substitution — `${step_name.output_key}` resolved
- [ ] **[FUNC]** Conditional `when` expressions — safe AST-based evaluation
- [ ] **[FUNC]** Step timeout — enforced per-step

### 16. Plugin System (`forge plugin`)

- [ ] **[FUNC]** `forge plugin list` — shows all installed plugins with status
- [ ] **[FUNC]** `forge plugin info <name>` — detailed plugin info
- [ ] **[FUNC]** `forge plugin activate <name>` — activates plugin
- [ ] **[FUNC]** `forge plugin deactivate <name>` — deactivates plugin
- [ ] **[FUNC]** `forge plugin install <name>` — installs from PyPI
- [ ] **[FUNC]** `forge plugin uninstall <name>` — uninstalls
- [ ] **[FUNC]** `forge plugin init mybackend` — generates plugin scaffold project
- [ ] **[FUNC]** Plugin validation — abstract method check, instantiation test before loading
- [ ] **[FUNC]** Activation persistence — `~/.forgeml/plugins.json` survives restarts

### 17. Publishing (`forge publish`)

- [ ] **[FUNC]** `forge publish hf --model ./output/final` — uploads to HuggingFace Hub
- [ ] **[FUNC]** `--repo-id` — custom repo name
- [ ] **[FUNC]** `--private` — private repository
- [ ] **[FUNC]** `forge publish modelcard --model ./output/final` — generates model card README
- [ ] **[FUNC]** Per-modality model card templates — text, vision, audio, multimodal, tabular
- [ ] **[FUNC]** `--auto-hardware` — auto-detects training hardware info

### 18. Hardware & Monitoring

- [ ] **[SMOKE]** `forge hardware` — displays GPU/CPU/RAM info with recommendations
- [ ] **[FUNC]** `forge hardware --json` — JSON output
- [ ] **[FUNC]** `forge hardware --task sft` — task-specific recommendations
- [ ] **[FUNC]** `forge tensorboard` — launches TensorBoard for training logs
- [ ] **[FUNC]** `forge tensorboard --port 6007` — custom port
- [ ] **[FUNC]** `forge tensorboard --no-browser` — suppress auto-open
- [ ] **[FUNC]** Ctrl+C graceful exit — no traceback on TensorBoard interrupt
- [ ] **[FUNC]** CUDA diagnostics — detects GPU/PyTorch mismatches, suggests pip commands

### 19. Cross-Cutting Features

- [ ] **[SMOKE]** `forge --version` — shows version
- [ ] **[SMOKE]** `forge --help` — shows all commands
- [ ] **[FUNC]** Auto-venv detection — CLI detects `.venv/` and re-execs under venv Python
- [ ] **[FUNC]** Rich markup escaping — `pip install forgeml[onnx]` renders correctly (no garbled markup)
- [ ] **[FUNC]** Subprocess Unicode — non-UTF8 process output doesn't crash (`safe_run()` with `encoding="utf-8"`)
- [ ] **[FUNC]** Rich model-loading progress bars — real download progress with file counts and ETA (not static spinner)
- [ ] **[FUNC]** tqdm suppression — only Rich progress bars visible during training
- [ ] **[FUNC]** Warning filters — `setup_warning_filters()` suppresses noisy framework warnings
- [ ] **[FUNC]** Backend extra mapping — missing backend error suggests correct pip extra name
- [ ] **[FUNC]** Venv extras detection — `detect_extras_from_config()` auto-detects correct extras
- [ ] **[FUNC]** Run ID propagation — consistent run IDs from CLI through backends
- [ ] **[FUNC]** Gated dataset handling — HF_TOKEN env var support with helpful error messages

### 20. Global CLI Flags

- [ ] **[SMOKE]** `--verbose` — increases output verbosity
- [ ] **[SMOKE]** `--quiet` — suppresses non-essential output
- [ ] **[SMOKE]** `--no-color` — disables Rich formatting

---

## Summary Statistics

| Category | Count |
|----------|-------|
| Top-level commands | 15 |
| Total subcommands | ~40 |
| Checklist items | ~190 |
| SMOKE tests | ~8 |
| FUNC tests | ~150 |
| E2E tests (GPU needed) | ~15 |
