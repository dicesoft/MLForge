# Changelog

All notable changes to ForgeML will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Jupyter notebooks**: 5 interactive notebooks covering all modalities — LLM fine-tuning quickstart, tabular ML classification, vision image classification, pipeline automation, and configuration deep dive. All use small models and limited samples for fast execution on consumer hardware
- **Agent-friendly CLI proposal**: `docs/agent-friendly-cli.md` documenting 11 improvements to make the CLI equally usable by humans and AI agents
- **README notebooks section**: Table linking all 5 notebooks with descriptions
- **Global `--json` flag**: Machine-readable JSON output on all commands (`train`, `eval`, `hardware`, `plugin list`, `convert`, `status`). Suppresses Rich formatting; errors emitted as JSON to stderr
- **Global `--non-interactive` / `--batch` flag**: Disables all interactive prompts (implies `--yes`). Auto-enabled when `CI=true` env var detected. All 15+ prompt sites audited and wrapped
- **`--set key=value` config overrides**: Repeatable option on all train commands to override config values without file I/O (`--set training.epochs=1 --set dataset.max_samples=100`). Auto-coerces types (int, float, bool, list, string)
- **Structured error output**: `@handle_errors` decorator on all command handlers. When `--json` active, errors emit JSON to stderr with type, code, and message
- **`train_result.json`**: Machine-readable result file written to output dir after every training run (atomic write via temp + `os.replace()`). Contains status, metrics, duration, timestamps
- **`forge config schema`**: Export Pydantic v2 JSON Schema with `--section` filter for partial exports
- **`forge config validate`**: Validate a config file against the schema without starting training
- **JSONL progress**: Non-TTY and `--json` mode emit `{"event":"train_step",...}` lines to stderr instead of Rich Live display. Rate-limited to 1 line/second
- **Stdin config support**: `--config -` reads config from stdin (YAML or JSON). Auto-enables `--non-interactive`
- **`forge status` command**: Project health check showing config validity, last run, available models, GPU state (Rich panel or JSON)
- **`--run-id` on train commands**: User-specified run identifier (validated: alphanumeric + hyphens, max 64 chars) for deterministic naming

### Added

- **README rewrite**: Visual-first README (1095 → 290 lines) with hero section, feature grid, minimal quick start, modality showcase, architecture diagram, and sample config
- **CONTRIBUTING.md**: Standalone contributing guide with dev setup, git workflow, and code conventions
- **MkDocs site enhancement**: Redesigned landing page with Material grid cards and tabbed examples, 8-section navigation, accessibility CSS, sitemap plugin
- **Content migration**: CLI reference expanded with maturity indicators (Stable/Beta/Experimental), data formats page, troubleshooting page, ML glossary (26 terms)
- **Visual asset infrastructure**: VHS tape scripts for reproducible screenshots/GIFs, Makefile with `make screenshots` target
- **Generated visual assets**: 3 VHS-recorded GIFs — `forge-init.gif` (init wizard), `forge-hardware.gif` (hardware detection), `forge-train-summary.gif` (training summary)
- **ForgeML branding**: SVG logo with anvil motif (deep purple/amber), social preview image placeholder
- **SEO improvements**: 15 PyPI keywords in pyproject.toml, MkDocs sitemap plugin, OpenGraph social plugin config
- **CI docs build**: `mkdocs build --strict` job added to GitHub Actions

### Fixed

- **EXIT_INTERRUPT constant**: Changed from 10 to 130 (was conflicting with EXIT_AUDIO_ERROR; 130 is standard Unix SIGINT convention)
- **Placeholder URLs**: All `YOUR_USERNAME` references replaced with `DiceSoft`
- **Install instructions**: Corrected to `git clone` + `pip install -e` (pre-release, not on PyPI)

### Added

- **Pipeline shell command support**: `PipelineStep` now supports `shell: true` to run arbitrary commands without the `forge` prefix. Uses `shlex.split()` for safe argument parsing (never `shell=True` in subprocess).
- **OptunaConfig `enabled` field**: `optuna.enabled: false` disables hyperparameter search while keeping config in place. Defaults to `true` for backward compatibility. All 5 train commands updated.
- **`supports_backend_config` ClassVar**: Backends declare whether they consume `backend_config`. Warning emitted when set on unsupported backends (axolotl and torchtune opt in).

### Fixed

- **Early GGUF model name rejection**: `forge train llm` now rejects GGUF model names immediately after config load, before dataset download — preventing wasted bandwidth on invalid configs.
- **`forge serve llamacpp` model validation**: Added validation cascade (LoRA adapter dirs, HF model dirs, non-GGUF files) with actionable error messages, matching `serve ollama` pattern.
- **`forge eval llm --list-tasks` without `--model`**: `--model` is now optional so `--list-tasks` works standalone. Evaluation without `--model` gives a clear error.
- **`forge init` always creates `pyproject.toml`**: `_write_project_pyproject()` now runs before the uv/pip branch, so pip-fallback projects also get a `pyproject.toml`.
- **Direct `GatedRepoError` detection**: Data loaders now catch `GatedRepoError` via `isinstance()` with string-matching fallback for older `huggingface_hub` versions.

- **Config menu: search_space sub-editor**: `forge config` → optuna → `search_space` now provides an interactive flow to add/remove hyperparameter search parameters (float/int with range + log scale, categorical with choices). Includes preset parameter names (learning_rate, epochs, batch_size, etc.) and custom entry.
- **ML-specific optuna metric choices**: `optuna.metric` picker now includes ML backend metrics (`val_accuracy`, `val_r2`, `val_f1`, `cv_accuracy_mean`, `cv_r2_mean`, `train_accuracy`, `train_r2`) alongside LLM metrics.
- **Task-aware optuna `search_space` defaults**: Adding optuna via `forge config` now pre-populates `search_space` with task-appropriate hyperparameters (e.g. text/ner gets learning_rate/epochs/weight_decay/warmup_steps/batch_size; tabular gets learning_rate/cv_folds; vision gets wider epoch/LR ranges).
- **Config section and field removal**: `forge config` main menu shows `- Remove {section}` entries for existing optional/modality sections. Inside sections, a `Remove a field` option lets you unset individual fields.

### Fixed

- **Optuna eval_loss fallback from log history**: When `trainer.evaluate()` fails silently after training, `eval_loss` is now extracted from `trainer.state.log_history` (computed during `eval_strategy` epochs). Applied to TRL SFT, TRL DPO, and Unsloth backends. Uses `setdefault` so explicit post-training evaluation takes precedence when available.
- **Optuna eval_loss support**: Optuna search now uses actual `eval_loss` instead of silently falling back to `train_loss`. Fixed by threading `val_dataset` through the entire Optuna pipeline (`train_llm.py` → `_train_utils.py` → `optuna_runner.py` → `backend.train()`), always running post-training evaluation when val_dataset exists (TRL SFT, DPO, and Unsloth backends), adding `eval_strategy`/`eval_dataset` to `DPOTrainer`, warning when optimizing eval metrics without validation data, and preventing silent eval→train metric cross-resolution.
- **Optuna metric cross-naming resolution**: Optuna search now resolves metrics across naming conventions — `eval_accuracy` maps to `val_accuracy` for ML backends, `val_loss` maps to `eval_loss` for LLM backends. Strips known prefixes (`eval_`, `val_`, `train_`, `cv_`) and tries all variants.
- **Early optuna import check for ML training**: `forge train ml` now checks for optuna installation immediately after config load (before data loading), preventing wasted time loading datasets only to fail on missing optuna.

### Added

- **Validation dataset split support**: `val_split` / `test_split` in `DatasetConfig` supports float fractions (auto-split) or HF split names. New `_apply_splits()` in data loader returns `{train, val, test}` dict. `forge train llm` displays split counts, processes val_dataset, and passes it to all 8 LLM backends.
- **Eval `--output`/`-o` JSON export**: All eval commands (`llm`, `gguf-perplexity`, `audio`, `ml`) now accept `--output` flag for JSON export via `EvalResult.to_dict()`.
- **Grouped `--list-tasks`**: `forge eval llm --list-tasks` now shows grouped tasks with subtask counts and popular benchmarks header. `list_available_tasks()` returns `dict[str, list[str]]` instead of flat list.
- **Expanded Rich training sparklines**: `RichProgressCallback` tracks entropy, grad_norm, and LR histories alongside loss with multi-line sparkline rendering. `RichTrainingSummaryCallback` shows entropy trend (collapse detection), grad norm trend (stability), and LR trend with schedule detection (cosine vs linear vs warmup).
- **Auto-resolve managed llama.cpp binary**: `forge serve llamacpp` automatically resolves the managed binary path; shows `--install-llamacpp` tip on "not found" errors. Ollama template warning lists available templates.

### Fixed

- **Ollama template detection**: `detect_template()` now checks parent directory for `.gguf` files.
- **Multimodal directory loading**: Directory paths now glob for `*.json` files with clear errors on 0 or 2+ matches.
- **Subprocess Unicode crashes**: `safe_run()` adds `encoding="utf-8"` and `errors="replace"` to prevent crashes on non-UTF8 process output.
- **Quantize next steps**: Ollama command in quantize "next steps" now shows `--name` flag.

### Changed

- **Backend `train()` signature**: All LLM backends (TRL, Unsloth, TRL-RL, Axolotl, torchtune, SentenceTransformers) accept `val_dataset` parameter.
- **TRL/Unsloth eval wiring**: SFT + DPO trainers wire `eval_dataset` and set `eval_strategy` from config; Unsloth adds baseline/post-training eval support.
- **llama.cpp server**: `start()` accepts `binary` parameter for custom binary paths.

### Added

- **GGUF extraction includes shared libraries**: `_extract_zip()` and `_extract_tarball()` now extract `.dll`, `.so`, and `.dylib` files alongside llama.cpp binaries. Fixes CUDA GGUF quantization crashes on Windows (exit code 0xC0000135 / `STATUS_DLL_NOT_FOUND`) caused by missing `cublas64_*.dll`, `cudart64_*.dll`, and `ggml-cuda.dll`.
- **`--gpu-backend` option for convert commands**: `forge convert gguf` and `forge convert quantize` accept `--gpu-backend auto|cuda|cpu|metal`. Auto mode detects CUDA, with automatic CPU fallback when CUDA DLLs are missing.
- **Pre-flight binary verification**: `LlamaCppManager.verify_binary_runnable()` tests whether downloaded llama.cpp binaries can actually load (catches missing DLL errors before the user hits a cryptic crash).
- **CPU fallback reinstall**: `LlamaCppManager.reinstall_cpu_fallback()` wipes CUDA binaries and re-downloads CPU-only builds when CUDA fails to load.
- **Config menu: field picker**: `forge config` section editing now shows a pick-a-field menu with current values instead of stepping through every field sequentially. Users pick which field to edit, ESC returns to the picker, "Done" returns to main menu.
- **Config menu: evaluation task presets**: Editing `evaluation.tasks` offers multi-select from 10 common lm-eval-harness benchmarks (arc_challenge, hellaswag, mmlu, etc.) plus manual entry.
- **Config menu: optuna metric presets**: `optuna.metric` field now shows common metrics (eval_loss, eval_accuracy, eval_f1, accuracy, f1, rmse) plus a `(custom)` option for free-text entry.
- **Documentation E2E walkthroughs**: Expanded 9 doc files (serving: ollama, vllm, gradio; exporting: onnx, coreml, tflite; publishing, optuna guide, evaluation guide) with prerequisites, full CLI walkthroughs, API examples, options tables, and troubleshooting sections.

### Fixed

- **GGUF quantization crash on Windows (0xC0000135)**: CUDA DLLs were silently discarded during binary extraction, causing `llama-quantize` to fail with `STATUS_DLL_NOT_FOUND`. Fixed by extracting all shared libraries alongside binaries.
- **`safe_run()` DLL error message**: Exit code 3221225781 now produces an actionable error message suggesting `--gpu-backend cpu` instead of a generic "command failed" error.

- **Rich model-loading progress bars** (`src/forgeml/utils/progress.py`): New `rich_model_loading` context manager that patches `tqdm` with a Rich progress bar during model downloads. Replaces `console.status` spinners across all 10 training backends (Unsloth, TRL, TRL-DPO, torchtune, Axolotl, Whisper, AudioClassification, VisionClassification, Diffusers, LLaVA, SentenceTransformers) and `predict_llm` / `lora_merge`. Shows real download progress with file counts and ETA instead of a static spinner.
- **`sentencepiece` in llamacpp extras**: Added `sentencepiece>=0.1.99` to the `llamacpp` dependency group. Required by `convert_hf_to_gguf.py` for Llama, Qwen, Gemma, and most LLM tokenizers.
- **Auto-merge LoRA adapters in GGUF conversion**: `forge convert gguf --auto-merge` automatically merges LoRA adapters with their base model before GGUF conversion. `--keep-merged` flag to retain the merged directory. New `src/forgeml/utils/lora_merge.py` utility with `read_adapter_base_model()` and `merge_lora_adapter()`.
- **Standalone LoRA merge command**: `forge convert merge-lora --adapter <path>` merges a LoRA adapter with its base model independently, with `--output` and `--dtype` options.
- **Config menu: ESC-to-go-back navigation**: ESC in any field editor returns to the section menu instead of exiting entirely. ESC in the main menu now prompts "Discard all changes?" instead of silently exiting.
- **Config menu: new fields**: 14 new fields across model (`classifier_dropout`, `vae`, `freeze_vision`), training (`beta`, `max_train_steps`, `early_stopping_patience`, `early_stopping_metric`, `mixed_precision`, `image_size`, `max_target_length`), and dataset (`min_per_class`, `trust_remote_code`, `num_classes`, `test_split`) sections.
- **Config menu: new field choices**: Added choice lists for `llamacpp.convert_type`, `llamacpp.quant_type` (18 quantization types), `training.mixed_precision`, `dataset.split`, and `dataset.format`.
- **Config menu: UX polish**: `(current)` marker on selected choices, `(ESC to go back)` hints, `(Enter to keep current)` hints on string/numeric fields.

### Fixed

- **GGUF conversion missing `sentencepiece`**: `convert_hf_to_gguf.py` crashes on Llama/Qwen/Gemma tokenizers with `ModuleNotFoundError: No module named 'sentencepiece'`. Fixed by adding `sentencepiece` to the `llamacpp` extras and auto-install loop. Converter pre-flight now checks all required packages in one pass instead of failing one-at-a-time.
- **LoRA merge GPU OOM auto-fallback**: `merge_lora_adapter()` now automatically retries on CPU when GPU runs out of memory, instead of raising a hard error. `forge convert gguf --auto-merge` shows "(will automatically retry on CPU)" hint.
- **GGUF converter uses wrong Python**: `convert_to_gguf()` defaulted to bare `"python"` instead of `sys.executable`, causing it to miss the active venv and its installed packages. Now defaults to `sys.executable`.
- **`pynvml` package rename**: Replaced `pynvml>=11.0` with `nvidia-ml-py>=12.0` in monitoring extras (`pynvml` is the legacy PyPI name).
- **GGUF convert script auto-download**: `forge convert gguf` now downloads `convert_hf_to_gguf.py` on-demand when binaries are already installed but the script is missing (existing installations). Previously the script was only downloaded during fresh `download_binaries()` calls.
- **Adapter-only directory detection in convert**: `forge convert gguf` now detects LoRA adapter-only directories (no full model weights) and errors early with clear merge instructions instead of a cryptic conversion failure.
- **Adapter-only directory detection in eval**: `forge eval llm` now detects PEFT adapter-only directories and automatically constructs `peft=` model_args for lm-eval-harness, allowing evaluation of adapter checkpoints without manual merging.
- **VRAM estimation formula**: Fixed `estimate_llm_vram_mb()` producing wildly inflated estimates (51 GB for a 9B/4bit/LoRA model). Separated training overhead (3x full vs 1.2x LoRA) from activation overhead (additive instead of multiplicative batch factor). Added `lora_enabled` parameter to all 10 backend callers.
- **GGUF model detection**: Added `_check_gguf_model_name()` early validation in all LLM backend `train()` methods. GGUF repos (e.g. `unsloth/Qwen3.5-9B-GGUF`) now produce a clear error with a suggestion to use the base model instead of a cryptic tokenizer error. Added warning in `forge init` when user enters a GGUF model name.
- **ONNX export optimum 2.x compatibility**: Fixed misleading "optimum not installed" error when optimum is installed but `optimum[exporters]` is missing. Added multi-path import fallback and actionable error messages distinguishing "not installed" from "wrong extras". Pinned `optimum>=1.17,<2.0` in pyproject.toml.
- **Windows file locking**: Replaced `NamedTemporaryFile` with `tempfile.mkstemp()` + `os.fdopen()` in llama.cpp binary download to avoid `[WinError 32]` on Windows. Added antivirus scanning delay.
- **Non-existent `forge setup llamacpp` references**: Replaced all 6 occurrences across manager.py, converter.py, convert.py, and Documentation.md with the actual `--install-llamacpp` flag.
- **Hardware monitor GPU/VRAM display**: Fixed GPU row not rendering when `pynvml` is unavailable. VRAM (via `torch.cuda`) now shows independently of GPU utilisation. Added `torch.cuda.utilization()` fallback for GPU%. Added `pynvml` and `psutil` to the `monitoring` dependency group.

### Changed

- **llama.cpp manager updated**: Bumped default version from b4920 to b8189, updated GitHub org from `ggerganov` to `ggml-org`, updated asset naming to new format (CUDA 13.1, `.tar.gz` for macOS/Linux), added tar.gz extraction support, added `winget install llama.cpp` in error messages as alternative install method.

### Previous Fixes

- **nibabel mock leak**: Replaced module-level `sys.modules["nibabel"] = MagicMock()` in `test_vision_data.py` with a scoped `monkeypatch` autouse fixture that cleans up after each test — fixes 9 cross-module test failures in `test_data.py` and `test_training_cpu.py`
- **Dataset size estimation tests**: Fixed 4 `@pytest.mark.skip`-ed tests — corrected patch targets from `forgeml.data.vision_loader.load_dataset_builder` to `datasets.load_dataset_builder`, added `HfApi` mock for fallback path
- **HF temp directory tracking test**: Removed skip, fixed Windows path separator assertion (`str()` → `Path()`)
- **Augmentation empty-methods early return**: `apply_vision_augmentation` and `apply_audio_augmentation` now check for empty methods list **before** importing optional deps (albumentations/audiomentations), so `methods=[]` no longer requires the optional package — fixes 2 skipped tests

### Added — Phase 4: Power + Polish

#### Phase 0 — Prerequisite Refactors

- **Config escape hatch**: `ForgeConfig.backend_config: dict[str, Any]` passthrough field for backend-specific options not covered by the standard config schema
- **Consolidated backend registration**: All 15 existing backends now declare `extra_name` and `priority` as `ClassVar` attributes; registry builds priority maps dynamically instead of hardcoded fallbacks
- **CLI god module splits**: `predict.py` (1,702→28 lines) and `train.py` (1,609→28 lines) split into per-modality submodules (`predict_llm.py`, `predict_vision.py`, `train_llm.py`, etc.) with shared utilities in `_predict_utils.py` and `_train_utils.py`
- **Externalized init templates**: `init_cmd.py` reduced from 1,025 to 869 lines by externalizing template generation logic
- **CI/CD foundation**: GitHub Actions workflows for testing (`ci.yml`) and linting (`lint.yml`)

#### Phase 4A — New Text Tasks & Backends

- **4 new text task types**: `text/ner` (NER/token classification), `text/summarization`, `text/translation`, `text/qa` (question answering) — all registered with TaskInfo and template configs
- **Torchtune backend** (`backends/torchtune_backend.py`): Recipe-based PyTorch fine-tuning (priority=70), config translation from ForgeML YAML to torchtune recipe format, supports all 12 text tasks
- **Enhanced model cards** (`publishing/model_card.py`): Per-modality templates (text, vision, audio, multimodal, tabular), auto hardware detection, `forge publish modelcard` standalone command
- **Template configs**: `text-ner.yaml`, `text-summarization.yaml`, `text-translation.yaml`, `text-qa.yaml`

#### Phase 4B — Mobile Export & Production Serving

- **CoreML export** (`export/coreml.py`): `CoreMLExporter` extending `BaseExporter`, macOS-only with platform validation, float16/float32 precision, `forge convert coreml` command
- **TFLite export** (`export/tflite.py`): `TFLiteExporter` with PyTorch→ONNX→TFLite pipeline, post-training quantization, delegate selection (GPU/NNAPI/Hexagon), `forge convert tflite` command
- **BaseServingBackend ABC** (`serving/base.py`): Abstract base for serving backends with `start()`, `stop()`, `is_running`
- **vLLM serving** (`serving/vllm_server.py`): High-throughput LLM serving with OpenAI-compatible API, tensor parallelism, Linux-only, `forge serve vllm` command
- **Gradio demo generator** (`serving/gradio_demo.py`): 7 task-specific auto-generated web interfaces, `forge serve gradio` command
- **ServingError**: New exception (exit code 14)

#### Phase 4C — Extended Backend & Plugin System

- **Axolotl backend** (`backends/axolotl.py`): DeepSpeed ZeRO/FSDP multi-GPU training (priority=80), supports all 12 text tasks, config translation to Axolotl YAML format
- **Plugin system** (`plugins.py`, `cli/plugin.py`): Third-party backend discovery via `importlib.metadata.entry_points(group="forgeml.backends")`, explicit activation management (`~/.forgeml/plugins.json`), plugin scaffold generation, `forge plugin list/info/activate/deactivate/install/uninstall/init` commands
- **PluginError**: New exception (exit code 15)
- **MkDocs documentation**: 26 pages with Material theme (`mkdocs.yml`), covering getting-started, training, serving, exporting, plugins, CLI reference, and more

#### Phase 4 — Dependencies

- **New pyproject.toml extras**: `torchtune`, `axolotl`, `coreml`, `tflite`, `vllm`, `gradio`, `docs`
- **Tests**: 241+ new Phase 4 tests across 12 test files (test_registry, test_new_text_tasks, test_torchtune_backend, test_axolotl_backend, test_coreml_export, test_tflite_export, test_vllm_serve, test_gradio_serve, test_plugin_system, test_model_card_enhanced)

### Improved — HW Monitor, Streaming Tag, Baseline & Markup Fixes

- **HW monitor GPU detection**: GPU detection now runs eagerly at construction time with lazy retry on first `sample()`, fixing missing GPU%/VRAM rows when `on_train_begin` fired late
- **HW monitor refresh rate**: Display builders (`RichProgressCallback`, `ForgeProgressDisplay`) now call `_maybe_sample()` on every Rich Live refresh, providing smooth ~2-4 Hz updates instead of only on callback hooks; default sample interval reduced from 1.0s to 0.5s
- **HW monitor panel border**: Hardware panel now uses `rich.panel.Panel` with dim border and bold title for visual alignment
- **Streaming tag**: Training summary shows `[streaming]` tag next to dataset name when `dataset.streaming: true`
- **Vision classification `--baseline`**: Added pre/post-training evaluation to `VisionClassificationBackend` (was a no-op), matching the pattern used by TRL/Whisper/Audio/LLaVA backends
- **Rich markup escaping**: `error()`, `warning()`, `info()` in console.py now escape message text via `rich.markup.escape()`, preventing `pip install forgeml[onnx]` from being garbled by Rich interpreting `[onnx]` as a style tag
- **Optuna guide**: New `docs/optuna-guide.md` with step-by-step usage, searchable parameters, samplers, pruners, and examples
- **Evaluation guide**: New `docs/evaluation-guide.md` covering all 6 eval commands with CLI examples and typical workflows

### Added — Predict Output, HW Monitor, Dataset & Multimodal Fixes

- **Predict `--output`/`-o`**: All 5 predict subcommands (vision, ml, audio, multimodal, llm) can now save results to file; supports `.json`, `.jsonl`, `.csv`, `.txt` with per-kind column layouts
- **Live hardware monitor**: Training displays a real-time HW utilization panel with sparklines showing GPU%, VRAM, CPU%, and RAM usage over the last 60 seconds; integrated into all training backends
- **Dataset size check fix**: `estimate_dataset_size()` now falls back to HfApi file metadata for partitioned parquet datasets that report 0 bytes via `builder.info`; shared utility in `data/size_utils.py` replaces duplicate code in loader/vision_loader
- **Dataset size check for audio/multimodal**: `forge train audio` and `forge train multimodal` now prompt for confirmation when downloading datasets >1 GB (previously only LLM and vision had this check)
- **Multimodal HF messages format**: `multimodal_loader` now recognizes the HF chat format (`messages` column with `role`/`content` structure) used by datasets like `HuggingFaceH4/llava-instruct-mix-vsft`; also handles `images` (plural) column
- **Tests**: 69 new unit tests across 4 test files (`test_predict_output`, `test_hw_monitor`, `test_size_utils`, `test_multimodal_loader`)

### Added — Predict Commands & Serving Improvements

- **`forge predict ml`**: Run inference on trained classical ML models (sklearn, XGBoost, LightGBM, CatBoost, Prophet) with CSV/Parquet input; supports classification, regression, and Prophet time series forecasting via `--periods`
- **`forge predict audio`**: Run inference on trained audio models; auto-detects ASR (Whisper) vs classification from model config; supports `.wav`, `.mp3`, `.flac`, `.ogg`, `.opus`, `.m4a` files
- **`forge predict multimodal`**: Run VLM inference (LLaVA) with image + text prompt; supports LoRA adapters and full models
- **ML model resolution**: `_resolve_ml_model_path()` scans for `model_meta.json` since ML models save in `<run-id>/` not `<run-id>/final/`
- **ML model loader**: `_load_ml_model()` handles all 5 ML backend formats with proper error messages and install hints
- **Audio file collection**: `_collect_audio_files()` helper mirrors `_collect_images()` for audio inputs
- **ASR/ML formatters**: Dedicated table/json/csv formatters for transcriptions and tabular predictions
- **Chat model validation**: `forge chat` now rejects LoRA adapter dirs and HF model dirs with guidance to use `forge predict llm` or `forge convert gguf`
- **Serve model validation**: `forge serve ollama` validates model path is a GGUF file, rejecting LoRA adapters, HF model dirs, and non-GGUF files with actionable error messages
- **Ollama chat model field**: `ChatSession` now passes the model name in API requests for correct Ollama routing
- **Refactored formatters**: `_output_table()` and `_output_csv()` accept `source_key` param for reuse across vision and audio classification
- **Tests**: 24 new unit tests across 4 test files (`test_predict_ml`, `test_predict_audio`, `test_predict_multimodal`, `test_predict_llm`)

### Added — Phase 3: Audio, Multimodal, Classical ML & Cross-Cutting Infrastructure

#### Phase 3a — Audio & Multimodal

- **Whisper backend** (`backends/whisper.py`): Fine-tune OpenAI Whisper models for ASR with Seq2SeqTrainer, 16kHz resampling, WER evaluation
- **Audio classification backend** (`backends/audio_classification.py`): Audio event/scene classification using HF Trainer with AutoModelForAudioClassification
- **LLaVA backend** (`backends/llava.py`): Vision-language model fine-tuning for image captioning and visual QA
- **Audio data loader** (`data/audio_loader.py`): CommonVoice, LibriSpeech, HF Hub, and local audio file loading with 16kHz resampling
- **Multimodal data loader** (`data/multimodal_loader.py`): Interleaved image-text dataset loading for VLM training
- **Data augmentation** (`data/augmentation.py`): Image (crop, flip, jitter), audio (time stretch, pitch shift, noise), and text (synonym replacement, back-translation) augmentation
- **Audio evaluation** (`evaluation/audio_eval.py`): WER/CER for ASR, accuracy/F1 for classification
- **Task types**: `audio/asr`, `audio/classification`, `multimodal/vlm` with modality enum (AUDIO, MULTIMODAL)
- **CLI commands**: `forge train audio`, `forge train multimodal`, `forge data augment`, `forge eval audio`
- **Config models**: `AudioConfig`, `MultimodalConfig`, `AugmentationConfig` in Pydantic v2
- **Templates**: `audio-asr.yaml`, `audio-classification.yaml`, `multimodal-vlm.yaml`
- **Samples**: `whisper-arabic.yaml`, `llava-vlm.yaml`
- **Backend ABCs**: `AudioBackend`, `MultimodalBackend` extending BaseBackend

#### Phase 3b — Classical ML & Tabular

- **sklearn backend** (`backends/sklearn_backend.py`): RandomForest, GradientBoosting, SVM, LogisticRegression, KNN for classification/regression
- **XGBoost backend** (`backends/xgboost_backend.py`): GPU-accelerated gradient boosting with early stopping
- **LightGBM backend** (`backends/lightgbm_backend.py`): Histogram-based gradient boosting
- **CatBoost backend** (`backends/catboost_backend.py`): Native categorical feature handling
- **Prophet backend** (`backends/prophet_backend.py`): Time series forecasting with seasonality detection
- **Tabular data loader** (`data/tabular_loader.py`): CSV/Parquet loading, missing value imputation, categorical encoding, stratified splits
- **ML evaluation** (`evaluation/ml_eval.py`): Accuracy, F1, AUC-ROC, RMSE, MAE, R², confusion matrices
- **VLM evaluation** (`evaluation/vlm_eval.py`): VLMEvalKit integration for vision-language benchmarks
- **ML ONNX export** (`export/ml_onnx_export.py`): ONNX export for sklearn/XGBoost/LightGBM/CatBoost via skl2onnx/onnxmltools
- **Task types**: `tabular/classification`, `tabular/regression`, `tabular/timeseries` with TABULAR modality
- **CLI commands**: `forge train ml`, `forge eval ml`, `forge convert gguf-vision`
- **Backend ABC**: `TabularBackend` extending BaseBackend
- **Templates**: `tabular-classification.yaml`, `tabular-regression.yaml`, `tabular-timeseries.yaml`
- **Samples**: `xgboost-classification.yaml`, `prophet-timeseries.yaml`

#### Phase 3c — Cross-Cutting Infrastructure

- **Optuna HPO** (`search/optuna_runner.py`): Config-driven hyperparameter search with search space types (uniform, log_uniform, int, categorical), HF Trainer pruning callback, study persistence
- **Pipeline runner** (`pipeline/`): DAG-based multi-step workflows with Kahn's algorithm topological sort, variable substitution, conditional `when` expressions, timeout, resume
- **Safe expression evaluator** (`pipeline/expressions.py`): AST-based expression evaluation with strict node whitelist — no `eval()`, `exec()`, or `compile()`
- **Pipeline executor** (`pipeline/executor.py`): Subprocess execution with argument lists (no `shell=True`), stdout/stderr capture, timeout enforcement
- **Pipeline state** (`pipeline/state.py`): JSON-based state persistence for resume and re-run
- **Pipeline config** (`config/pipeline.py`): PipelineConfig, PipelineStep Pydantic v2 models
- **DVC data versioning** (`data/versioning.py`): Thin wrapper for DVC init/track/push/pull/status
- **Cleanlab validation** (`data/cleanlab_validation.py`): Automated label error, duplicate, and outlier detection
- **CLI commands**: `forge run` (with `--dry-run`, `--resume`, `--step`), `forge data version`, `forge data validate`
- **Pipeline config**: `configs/pipelines/full-llm-pipeline.yaml` (5-step LLM workflow example)
- **Optuna auto-detection**: All 5 train commands detect `optuna.enabled: true` in config
- **Error hierarchy**: `AudioError` (10), `DataPipelineError` (11), `SearchError` (12), `PipelineError` (13)

#### Phase 3 — Dependencies

- **New pyproject.toml extras**: `audio`, `multimodal`, `augmentation`, `ml`, `xgboost`, `lightgbm`, `catboost`, `timeseries`, `optuna`, `dvc`, `cleanlab`, `nlpaug`
- **Tests**: 200+ new unit tests across 10 test files (test_audio, test_multimodal, test_augmentation, test_tabular, test_ml_export, test_regression_phase3a, test_regression_phase3b, test_phase3c, test_pipeline_integration, test_expression_security)

### Added — Template System, VRAM Estimation & Baseline Comparison

- **Out-of-box templates**: All 21 config templates now use real HuggingFace datasets and working defaults — `forge init` → `forge train` works immediately for every task type
- **Baseline comparison**: `--baseline` flag on all 5 train commands evaluates before and after training, displaying a Rich comparison table (green=improvement, red=degradation)
- **VRAM estimation**: Uses HuggingFace Accelerate meta-device model loading for accurate VRAM estimates; falls back to regex-based param extraction from model name
- **VRAM safety check**: Warns when estimated VRAM exceeds GPU capacity with confirmation prompt
- **Tabular data generation**: `forge init` with tabular templates auto-generates sample CSV data (iris, regression, timeseries) so training works immediately
- **`subset` field**: Added `DatasetConfig.subset` for HuggingFace dataset subset selection (e.g., `sentence-transformers/all-nli` subset `triplet`)
- **Backend extra mapping**: `get_backend()` error messages now suggest the correct pip extra name (e.g., `pip install forgeml[audio]` not `forgeml[whisper]`)
- **Venv extras detection**: `detect_extras_from_config()` now maps audio, multimodal, and tabular task types to correct pip extras
- **Backend-specific tabular extras**: XGBoost, LightGBM, CatBoost backends detected in config trigger their respective pip extras
- **`baseline_metrics` field**: `TrainResult` now carries pre-training baseline metrics for comparison
- **Baseline evaluation**: HF Trainer-based backends (TRL SFT, DPO, Whisper, Audio Classification, LLaVA) run `trainer.evaluate()` before and after training when `--baseline` is used

### Fixed — Template & Dependency Issues

- **Template placeholders**: Replaced `your-org/` placeholder datasets with real HuggingFace datasets across 10 templates
- **Duplicate comment blocks**: Removed duplicated `# Optional: limit dataset size...` blocks in DPO, RLHF, KTO, ORPO templates
- **Missing audio deps**: Added torch, transformers, datasets, accelerate to `audio` extra in pyproject.toml
- **Missing multimodal deps**: Added torch, transformers, datasets, accelerate to `multimodal` extra in pyproject.toml
- **Missing ultralytics dep**: Added datasets to `ultralytics` extra in pyproject.toml
- **Tabular target columns**: Fixed tabular templates to match auto-generated CSV column names (Species, mpg)
- **Embedding sample config**: Added missing `subset: "triplet"` to bge-embedding.yaml
- **Model sizes**: Changed text-code template model from 7B to 1.5B (Qwen2.5-Coder-1.5B), text-completion from Llama-3.1-8B to TinyLlama-1.1B for quick experimentation

### Changed

- **Backend API**: `train()` signature now accepts `baseline: bool = False` across all 19 backends
- **Dependencies**: Audio and multimodal extras are now self-contained with all required packages

### Added

- **`num_classes` config**: Limit how many classes from the dataset are used (randomly selected with seed) via `DatasetConfig.num_classes`
- **`val_split` / `test_split` config**: Run validation during training and/or test evaluation after training (float fraction or HF split name) via `DatasetConfig`
- **`eval_strategy` / `eval_steps` config**: Control when evaluation runs ("epoch" or "steps") via `TrainingConfig`
- **Validation accuracy metric**: Vision classification backend computes accuracy via `_compute_metrics()` during evaluation
- **Eval metrics in TUI**: Rich progress bar now shows `eval_loss` and `eval_acc` on a separate cyan line during validation; training summary panel shows best eval accuracy and best eval loss
- **Model input info**: Vision classification backend logs expected input dimensions and active transforms (resize, center_crop, rescale, normalize) after loading the image processor
- **Source image dimensions**: `forge train vision` displays source image resolution stats (avg, min, max) from validation
- **HF dataset metadata**: Dataset info line now shows total sample count and class count from HF Hub metadata
- **Extraction progress**: HF vision dataset extraction and scanning now show Rich progress indicators
- **`forge predict` command**: New CLI command for running predictions on trained models
- **`find_latest_model_dir()`**: Helper function to locate the most recently modified model directory under an output path
- **`test_split` config**: Added `test_split` option to sample and template configs
- **Interactive prompts**: `num_classes` and `val_split` prompts in `forge init` for vision and all tasks respectively
- **Stratified train/val/test split**: `_split_vision_data()` preserves class balance when splitting datasets
- **Class-balanced sampling**: `max_samples` now uses stratified sampling (`_stratified_select` / `_stratified_take`) for proportional class representation instead of sequential selection that biased toward early classes in sorted datasets
- **`min_per_class` config**: New `DatasetConfig.min_per_class` field sets minimum samples per class for balanced sampling (streaming mode)
- **ImageFolder extraction**: HF vision datasets now extract to class subdirectories (`data/n01532829/000000.jpg`) via `extract_hf_vision_to_disk()` instead of flat `image_00000000.jpg` files
- **String label pipeline**: Extracted labels are now strings (resolved class names) matching what the backend `label2id` mapping expects, fixing label lookup mismatches
- **`forge data prepare`**: New CLI command to download and validate datasets without starting training
- **Dataset size checking**: Text data loader now estimates HF dataset size before download and prompts user for datasets >1GB (consistent with vision loader)
- **max_samples support**: `DatasetConfig` now supports `max_samples` field to limit dataset size; uses random selection for better representation
- **Streaming mode**: `DatasetConfig` now supports `streaming: true` for memory-efficient partial dataset loading via HF streaming
- **Dataset download confirmation**: `forge train llm --yes` flag now skips large dataset confirmation prompts
- **Template updates**: All config templates include commented examples for `max_samples` and `streaming` options
- **Auto-venv**: CLI auto-detects `.venv/` in forge projects and re-execs under the venv Python — no manual activation needed
- **Sample templates**: `forge init` accepts sample config names (e.g. `--template tinyllama-alpaca`) alongside task types
- **uv-first project setup**: `forge init` writes a `pyproject.toml` and runs `uv sync` when uv is available; falls back to `python -m venv` + pip
- **Editable install detection**: Scaffolded projects inherit the local ForgeML checkout via `[tool.uv.sources]` when installed in editable mode
- **Rich training TUI**: Sparkline loss trends, composite 3-line progress display (bar, metrics, sparkline)
- **Training summary panel**: Post-training panel shows run ID, duration, loss trend sparkline with % change
- **DPO Rich progress**: DPO training now uses the same Rich progress UI as SFT
- **Warning filters**: Centralized `setup_warning_filters()` in console module for cleaner training output
- **TensorBoard CLI**: New `forge tensorboard` command to launch TensorBoard for post-training analysis
- **TensorBoard port wait**: `launch_tensorboard()` now waits for the port before opening the browser
- **CUDA diagnostics**: `diagnose_cuda_status()` detects GPU/PyTorch mismatches and suggests pip install commands
- **4bit quantization**: TRL SFT and DPO backends now support bitsandbytes 4bit quantization on CUDA
- **Run ID propagation**: Run IDs flow from CLI through backends for consistent tracking

### Fixed

- **Validation covers all splits**: `load_vision_data()` now validates train + val + test images together, fixing undercounted "valid images" stat
- **`num_labels` mismatch warning**: Vision classification backend warns when `config.model.num_labels` disagrees with actual class count and uses actual count
- **Noisy warning filters**: Suppressed `logging_dir` deprecation and `expandable_segments` warnings in vision training
- **tqdm suppression in vision**: Model loading and saving now suppress tqdm bars via `_suppress_tqdm()` context manager
- **Class filtering after extraction**: Extracted class list now reflects only classes actually present in sampled data, with a warning when coverage is partial
- **`_stratified_take()` shuffle**: Streaming datasets are now shuffled before scanning, discovering all classes instead of only the first ~6 from sorted streams
- **`_stratified_take()` scan limit**: Increased from 3x to 10x/20x `max_samples` (capped at 50k/100k) for better class coverage in streaming mode
- **tqdm suppression**: Suppress `dataset.map()` and TRL internal tqdm bars during training — only Rich progress bars visible
- **Init sample prompts**: `forge init` with sample templates now prompts for dataset size, epochs, and backend
- **TensorBoard Ctrl+C**: Graceful exit with no traceback when pressing Ctrl+C during `forge tensorboard`
- **TRL Backend**: Fixed LoRA target module detection for GPT-2 models (uses `c_attn`, `c_proj` instead of `q_proj`, `v_proj`)
- **TRL Backend**: Added compatibility for TRL 0.29+ API with `SFTConfig` and `processing_class`
- **TRL Backend**: Updated deprecated `no_cuda` and `use_mps_device` to `use_cpu` in TrainingArguments
- **TRL Backend**: Removed HF PrinterCallback to prevent raw dict output breaking Rich Live display
- **Unsloth Backend**: Fixed `check_requirements()` to catch `NotImplementedError` when no GPU is available
- **Config Templates**: Fixed `r` -> `rank` in LoRA config, `warmup_ratio` -> `warmup_steps`, removed unsupported fields
- **Backend Registry**: Fixed pip install command quotes in error messages
- **Gitignore**: Fixed `venv/` pattern matching `src/forgeml/venv/` package directory
- **TensorBoard startup**: Better error reporting when TensorBoard crashes on launch
- **Sample Configs**: Added missing `streaming` option comment to all sample configs (vit-imagenet, tinyllama-alpaca, qwen-coder-code, bge-embedding, yolov8-detection, sdxl-lora)
- **Vision HF Datasets**: HuggingFace Hub vision datasets now supported with automatic size checking, user confirmation for large downloads (>1GB), and extraction to temporary directories
- **Backend Hints**: Task-specific pip install hints when backend requirements not met (vision/classification → [vision], vision/object_detection → [ultralytics], etc.)
- **Venv Extras Detection**: `detect_extras_from_config()` now auto-detects correct extras for vision and embedding tasks
- **Init Command**: Fixed train subcommand detection to read from actual config file rather than relying on template name
- **Init Command**: `--dataset-size` now sets `max_samples` instead of broken split slicing (compatible with streaming)
- **Vision Templates**: Removed duplicate `max_samples` comments in vision config templates

### Changed

- **Backend API**: `train()` signature now accepts `quiet`, `run_id`, and `log_file` parameters
- **Dependencies**: Added `beaupy>=3.0` as core dependency for interactive prompts
- **Dependencies**: Added `bitsandbytes>=0.43` to trl extra for 4bit quantization
- **Dependencies**: Made `unsloth` and `trl` dependency groups self-contained with all required packages
- **Dependencies**: Added `setuptools>=70,<82` to monitoring extra (pins away from pkg_resources removal)
- **Config models**: `output.dir` and `monitoring.log_dir` now resolve to absolute paths
- **DatasetConfig**: Changed from `extra="forbid"` to `extra="allow"` for flexibility
- **Dependencies**: Added `accelerate>=0.30` to `vision` extras (required by HF Trainer)
- **Init command**: Simplified next-steps output (no manual venv activation needed)
- **Sample config**: Added `backend: auto` to tinyllama-alpaca sample

## [0.1.0] - 2026-02-26

### Added

- Initial release of ForgeML
- CLI commands: `train`, `convert`, `serve`, `chat`, `hardware`, `init`
- Training backends: Unsloth (SFT/QLoRA), TRL (SFT/DPO)
- llama.cpp integration: binary manager, GGUF converter, quantizer, server
- Ollama integration: Modelfile generation, serve command
- Hardware detection: GPU/CPU/RAM with recommendation matrix
- Config system: Pydantic models, YAML loader, per-task defaults
- Data layer: Loader, formats, processors, validation
- Monitoring: TensorBoard integration
- Interactive project initialization with templates
- Comprehensive test suite (300 tests)
