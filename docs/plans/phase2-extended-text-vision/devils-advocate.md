# Phase 2 Devil's Advocate Review

Critical analysis of the Phase 2 plan (Extended Text + Vision) for ForgeML.
Covers architectural risks, dependency hazards, failure modes, scope concerns,
backwards-compatibility traps, security issues, and missing test coverage.

---

## 1. CRITICAL: Scope Is Too Large for One Phase

Phase 2 attempts to deliver **12 distinct features** in a 4-week window:

1. RLHF/PPO/KTO/ORPO (4 new training algorithms)
2. Continued pretraining (text/completion -- already partially exists)
3. Code finetuning (text/code)
4. sentence-transformers backend (text/embedding, text/retrieval)
5. Vision classification (timm, HF ViT)
6. Object detection (Ultralytics YOLO)
7. Image generation (Diffusers -- LoRA, DreamBooth)
8. lm-eval-harness benchmarking
9. GGUF perplexity benchmarking + quant comparison
10. HuggingFace Hub publishing
11. ONNX export (vision + classical)
12. New CLI commands (forge train vision, forge eval llm, forge publish hf, etc.)

**Risk**: This is roughly 3 features per week including new modalities, new
backends, new CLI surfaces, and new external integrations. Each of items 4-7
introduces an entirely new model domain with distinct data pipelines, evaluation
metrics, and failure modes. Phase 1 delivered ~6 features in 4 weeks with a
single modality.

**Recommendation**: Split Phase 2 into sub-phases:
- Phase 2a: Extended text (RLHF/PPO/KTO/ORPO, code, embedding/retrieval, eval, Hub publishing)
- Phase 2b: Vision (classification, detection, generation, ONNX)

This lets 2a ship and stabilize before vision adds an entirely new data domain.

---

## 2. CRITICAL: Architectural Bottlenecks in Current Codebase

### 2.1 BaseBackend is LLM-Centric

`src/forgeml/backends/base.py` defines:

```python
class BaseBackend(ABC):
    def train(self, config: ForgeConfig, dataset: Any, ...) -> TrainResult

class LLMBackend(BaseBackend):
    def merge_lora(self, model_path, output_path) -> str
    def get_tokenizer(self, config) -> Any
```

**Problem**: There is no `VisionBackend` or `EmbeddingBackend` base class. Vision
backends need different abstractions:
- `get_transforms()` instead of `get_tokenizer()`
- `export_onnx()` instead of `merge_lora()`
- Evaluation via mAP/mIoU rather than loss/perplexity
- Image augmentation pipelines rather than text formatting

The `TrainResult` dataclass (`model_path`, `metrics`, `run_id`, `artifacts`,
`duration_seconds`, `checkpoint_path`) is text-oriented -- vision tasks need
result fields like `best_epoch`, `confusion_matrix_path`, `class_map`, and
detection tasks need `mAP@50`, `mAP@50:95`.

**Risk**: Forcing vision/embedding backends into the `BaseBackend` contract will
either (a) produce bloated "god" base classes, or (b) require `Any`-typed escape
hatches everywhere, defeating the purpose of the type system.

**Recommendation**: Introduce modality-specific backend ABCs:
- `VisionBackend(BaseBackend)` with `get_transforms()`, `export_onnx()`
- `EmbeddingBackend(BaseBackend)` with `encode()`, `get_similarity_fn()`
- Extend `TrainResult` with an `extras: dict[str, Any]` field for modality-specific
  metrics, or create `VisionTrainResult(TrainResult)`.

### 2.2 Backend Registry Has Hardcoded Priority

`src/forgeml/backends/registry.py:72`:
```python
priority = ["unsloth", "trl"]
```

This is hardcoded to LLM backends. Adding timm, ultralytics, diffusers,
sentence-transformers means this priority list must be extended per-modality.
The current `get_for_task()` function iterates all backends linearly and checks
`task_type in instance.supported_tasks`.

**Risk**: With 8+ backends registered, every `get_for_task()` call instantiates
all backends and calls `check_requirements()` on each. The `check_requirements()`
for Ultralytics or Diffusers will import heavy modules, causing severe startup
latency (~5-10 seconds per heavy import check).

**Recommendation**: Group priority by modality in the registry. Make
`check_requirements()` lightweight (check `importlib.util.find_spec()` first,
defer actual import). Consider a two-phase check: fast `has_package()` then
lazy `full_check()`.

### 2.3 ForgeConfig Has `extra="forbid"` Everywhere

`src/forgeml/config/models.py`:
```python
class ForgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ...
    lora: LoRAConfig = LoRAConfig()
    llamacpp: LlamaCppConfig = LlamaCppConfig()
```

**Problem**: The root `ForgeConfig` uses `extra="forbid"`. Adding Phase 2
sections like `vision`, `diffusers`, `embedding`, `eval`, `hub` will break
ALL existing Phase 1 configs that don't have these keys, UNLESS every new
section has a default value. More critically, if a user upgrades ForgeML but
their config YAML has a typo like `vison:` (missing 'i'), the `extra="forbid"`
will catch it -- but ONLY if the section exists in the model. This is correct
behavior but requires careful migration.

Additionally, the `backend` validator is hardcoded:
```python
valid = {"auto", "unsloth", "trl"}
```
Phase 2 must add `timm`, `ultralytics`, `diffusers`, `sentence-transformers`,
`lm-eval`, etc. This validator must become dynamic based on registered backends.

**Risk**: Phase 1 config files will break if new required fields lack defaults.
Backend validation will reject any new backend name until the validator is updated.

**Recommendation**:
- Make the `backend` validator dynamic: pull valid names from the registry.
- Ensure every new config section (vision, eval, hub) has sensible defaults so
  Phase 1 YAMLs remain valid unchanged.

### 2.4 Data Pipeline Is Text-Only

`src/forgeml/data/` modules are entirely text-oriented:

- `formats.py`: `DataFormat` enum has only text formats (CHATML, ALPACA, SHAREGPT,
  DPO_PAIRS, COMPLETION). No image formats (COCO, VOC, YOLO, ImageFolder).
- `processors.py`: All processors produce a `text` column. Vision needs tensors,
  augmented images, bounding box labels.
- `validation.py`: Validates string columns. Image datasets need file existence
  checks, resolution validation, annotation format checks.
- `loader.py`: Only supports `.jsonl`, `.json`, `.csv`. Vision needs image
  directory loading, COCO JSON, YOLO txt annotations.

**Risk**: Attempting to shoehorn vision data through the text pipeline will
either break or produce an unmaintainable mess. The `process_dataset()` function
in `processors.py` assumes all data ends up in a `text` column.

**Recommendation**: Create a parallel `forgeml/data/vision/` module with:
- `VisionDataFormat` enum (imagefolder, coco, voc, yolo)
- `VisionLoader` (handles image directories, annotation files)
- `VisionProcessor` (augmentation pipelines via Albumentations/torchvision)
- `VisionValidator` (checks image integrity, label consistency)

### 2.5 The `train_llm` Command Does Too Much

`src/forgeml/cli/train.py` `train_llm()` is a 250-line function handling:
config loading, hardware detection, backend resolution, dataset loading,
validation, processing, monitoring setup, signal handling, and training execution.

**Risk**: Adding `train_vision`, `train_embedding` etc. as separate commands
will duplicate 60-70% of this logic (config loading, hardware detection,
confirmation, monitoring). But making it generic means the function becomes
even longer and harder to maintain.

**Recommendation**: Extract a `TrainingOrchestrator` class or `_run_training_pipeline()`
helper that handles the common flow, with hooks for modality-specific steps
(data loading, processing, backend selection).

---

## 3. CRITICAL: Dependency and Licensing Risks

### 3.1 Ultralytics AGPL-3.0 License

The design doc acknowledges Ultralytics uses AGPL-3.0. ForgeML is MIT-licensed.

**Problem**: AGPL-3.0 requires that any software that interacts with Ultralytics
over a network (or that users can interact with over a network) must also be
released under AGPL-3.0. If ForgeML bundles or imports Ultralytics as a
dependency, **ForgeML itself may be required to become AGPL-3.0**, or users
who serve models trained with ForgeML+Ultralytics via `forge serve` may be
in violation.

Even as an optional dependency (`pip install forgeml[ultralytics]`), the AGPL
viral clause applies to the combined work at runtime.

**Risk**: Legal liability for ForgeML users. Open-source projects that depend
on ForgeML may not be able to use the YOLO backend without changing their own
license. Commercial users may be blocked entirely.

**Recommendation**: Either:
- Drop Ultralytics entirely and use torchvision/HF Transformers for detection
  (DETR, Faster R-CNN, etc. -- all Apache 2.0)
- Make it crystal clear in docs/LICENSE that the YOLO backend is AGPL-3.0 and
  provide legal guidance
- Isolate Ultralytics in a subprocess (not imported into ForgeML's Python
  process) to argue it is a separate program

### 3.2 Torch Version Conflicts

Current `pyproject.toml` specifies `torch>=2.0`. But:
- Unsloth often requires specific torch versions (e.g., `torch==2.4.*`)
- sentence-transformers may pin `transformers>=4.34,<4.47` while TRL 0.29+ needs `transformers>=4.40`
- Diffusers may require specific `accelerate` versions that conflict with TRL
- Ultralytics bundles its own torch dependency management

**Risk**: Users who install `forgeml[all]` (or even `forgeml[trl,diffusers]`) may
hit version conflicts. Pip will silently downgrade packages or fail to resolve.

**Recommendation**:
- Test exact dependency resolution with `pip check` for all extra combinations
- Pin upper bounds for critical packages in optional dependencies
- Consider using dependency groups (PEP 735) or extras-based isolation
- Document known-working version combinations in a compatibility matrix

### 3.3 Optional Dependencies Will Balloon

Phase 1 has 5 extras groups (`dev`, `torch`, `unsloth`, `trl`, `monitoring`).
Phase 2 will need at minimum:
- `ultralytics` (YOLO)
- `diffusers` (Stable Diffusion)
- `sentence-transformers` (embeddings)
- `timm` (vision classification)
- `lm-eval` (lm-eval-harness)
- `onnx` (ONNX export)
- `hub` (huggingface_hub extras)
- `albumentations` (vision augmentation)

That is 13+ extras groups. The `[all]` extra becomes a massive install that
most users do not need.

**Risk**: Dependency resolution time increases non-linearly with package count.
Users hitting `pip install forgeml[all]` may wait 10+ minutes and still get
conflicts.

**Recommendation**: Create curated "meta" extras:
- `forgeml[text]` = trl + sentence-transformers + lm-eval
- `forgeml[vision]` = timm + diffusers + albumentations
- `forgeml[full]` = everything except AGPL packages
- Never include Ultralytics in `[all]` due to AGPL

---

## 4. HIGH: Failure Modes and Error Handling Gaps

### 4.1 GGUF Eval with Corrupted Models

Phase 2 adds `forge eval gguf-perplexity` and `forge eval gguf-compare`. These
will run llama.cpp's `perplexity` binary against GGUF files.

**Failure modes not handled**:
- Truncated/corrupted GGUF files (download interrupted, disk full during quant)
- GGUF version mismatch (model quantized with older llama.cpp, eval with newer)
- Extremely large context requests causing OOM in llama.cpp eval
- Network timeout when downloading eval datasets (WikiText-2 etc.)

The current `safe_run()` in `utils/subprocess.py` captures stderr but does not
parse llama.cpp-specific error messages (e.g., "failed to load model",
"not enough memory").

**Recommendation**: Add GGUF file integrity checking before eval (magic bytes,
metadata validation). Parse llama.cpp stderr for known error patterns and
translate them to user-friendly ForgeML errors.

### 4.2 HuggingFace Hub Auth Failures

`forge publish hf` will need HF_TOKEN authentication. Current code only
checks `os.environ.get("HF_TOKEN")` during dataset loading.

**Failure modes**:
- Token expired or revoked mid-upload (large model uploads take 30+ min)
- Token lacks write permission (read-only token used for publishing)
- Rate limiting during multi-file upload
- Network interruption during upload (no resume support in naive implementation)
- Repository name conflicts (user tries to publish to existing repo)

**Recommendation**: Use `huggingface_hub` library's `HfApi.upload_folder()`
which handles chunked upload, resume, and proper error codes. Validate token
permissions BEFORE starting the upload. Implement retry with exponential backoff.

### 4.3 ONNX Export Incompatibilities

ONNX export is notoriously fragile:
- Dynamic axes must be specified correctly for each model architecture
- Some PyTorch ops have no ONNX equivalent (e.g., some custom attention patterns)
- ONNX opset version compatibility varies across models
- Quantized models (4-bit, 8-bit) cannot be directly exported to ONNX
- Validation of exported ONNX model (onnxruntime inference check) is essential
  but slow

**Risk**: Users export a model, it appears to succeed, but inference produces
garbage because a custom op was silently replaced with a no-op.

**Recommendation**: Always run a validation inference after ONNX export
(compare a sample input/output between PyTorch and ONNX). Provide clear error
messages for unsupported operations. Consider using `optimum` library which
handles many of these edge cases.

### 4.4 Vision Data Loading: Large Dataset Handling

ImageNet-scale datasets (1.2M images, 150 GB) and COCO (330K images, 25 GB)
cannot be loaded into memory. Current `data/loader.py` uses HuggingFace
`datasets.load_dataset()` which handles lazy loading for text, but image
datasets have different characteristics:
- Need to verify all image files exist and are readable before training
- Corrupt images (truncated JPEG, 0-byte PNG) crash training mid-run
- Mixed image formats (JPEG, PNG, WebP, TIFF) need consistent handling
- Very large images (8K+) need pre-resize to avoid OOM during augmentation

**Recommendation**: Add a `forge data validate` command for vision that:
- Scans all images for corruption (PIL.Image.verify())
- Reports format/resolution statistics
- Flags outlier images (very small, very large, wrong aspect ratio)
- Runs BEFORE training, not during

---

## 5. HIGH: Backwards Compatibility Traps

### 5.1 Config Schema Migration

Phase 1 configs look like:
```yaml
task:
  type: text/chat
backend: auto
model:
  name: unsloth/llama-3-8b-bnb-4bit
```

The design doc v2 proposes a restructured config:
```yaml
task:
  type: text/chat
  format: chatml
model:
  base: meta-llama/Llama-3.1-8B-Instruct   # was "name"
training:
  backend: unsloth    # was top-level "backend"
  method: sft         # new field
```

**Problems**:
- `model.name` renamed to `model.base` -- breaks all Phase 1 configs
- `backend` moved from root to `training.backend` -- breaks all Phase 1 configs
- New required fields like `training.method` have no default
- `task.format` was previously in `dataset.format`

**Risk**: Every existing user's `forge.yaml` breaks on upgrade.

**Recommendation**: Either:
- Keep Phase 1 schema as-is and extend it (preferred -- minimal breakage)
- If restructuring is required, add a `config_version` field and migration logic
- Support both old and new field names with deprecation warnings

### 5.2 Task Registry Assumptions

`src/forgeml/tasks/text.py` registers tasks at import time. The `test_tasks.py`
fixture clears and re-registers tasks for each test. Adding vision tasks means:
- New `src/forgeml/tasks/vision.py` must be imported by `tasks/__init__.py`
- Tests must be updated to re-register vision tasks too
- The `Modality` enum already has VISION, AUDIO, MULTIMODAL -- but
  `TaskType.from_string("image/classify")` will fail because "image" is not
  a valid modality (it is "vision"). The test at `test_tasks.py:81` confirms
  this: `test_parse_unknown_modality` rejects "image/classify".

**Risk**: Confusion between "image" and "vision" modality naming. Users will
type `task: type: image/classification` and get a confusing error.

**Recommendation**: Add "image" as an alias for the "vision" modality, or
make the error message suggest "vision" when "image" is used.

---

## 6. MEDIUM: Security Concerns

### 6.1 trust_remote_code Is User-Configurable

`ModelConfig.trust_remote_code` defaults to `False` but can be set to `True`
in YAML. When True, HuggingFace will execute arbitrary Python code from the
model repository during model loading.

**Risk**: A malicious model card could execute arbitrary code on the user's
machine. This is a known attack vector in the HF ecosystem.

**Recommendation**: When `trust_remote_code=True` is set in config, print a
prominent security warning. Consider requiring `--yes` flag or explicit
confirmation before loading remote code.

### 6.2 Model/Dataset Downloads

The current codebase downloads llama.cpp binaries from GitHub releases with
SHA256 checksum verification (good). But model and dataset downloads via
`transformers` and `datasets` rely on HuggingFace Hub's integrity checks.

Phase 2 adds:
- ONNX model downloads (potentially from arbitrary URLs)
- HuggingFace Hub uploads (token handling)
- lm-eval-harness dataset downloads

**Risk**: Supply chain attacks via compromised model repositories. Pickle
deserialization in `.bin` model files. SafeTensors format mitigates this
for model weights, but tokenizer configs and custom code are still Python.

**Recommendation**: Default to SafeTensors format for all model loading.
Warn when `.bin` (pickle) files are loaded. Never use `torch.load()` with
`pickle_module` for untrusted sources.

### 6.3 Subprocess Command Injection

`utils/subprocess.py` correctly uses `shell=False` and argument lists. But
`converter.py` validates paths with a regex:
```python
_SAFE_PATH_RE = re.compile(r"^[a-zA-Z0-9_\-./\\:]+$")
```

This rejects spaces in paths. On Windows, paths like
`C:\Users\John Doe\Models\` will fail validation. This is already a latent
bug in Phase 1.

**Risk**: Users with spaces in their Windows username cannot use GGUF
conversion.

**Recommendation**: Remove the path regex validation for subprocess calls
(since `shell=False` already prevents injection). If validation is desired,
use `Path.resolve()` and check for null bytes only.

---

## 7. MEDIUM: Performance Concerns

### 7.1 GPU Memory Management Across Backends

Phase 2 backends have vastly different VRAM requirements:
- LLM SFT (7B, 4-bit): ~6 GB VRAM
- LLM DPO (7B, 4-bit): ~12 GB (model + reference model)
- LLM PPO (7B): ~24 GB (model + ref + reward + value head)
- Vision classification (ViT-L): ~4 GB
- Object detection (YOLOv8x): ~8 GB
- Image generation (SDXL LoRA): ~16 GB
- Image generation (DreamBooth): ~24 GB+

**Risk**: Users switching between tasks on the same GPU will hit OOM if the
previous model's tensors are not fully freed. PyTorch's CUDA memory allocator
does not always release memory back to the driver.

**Recommendation**: Add `torch.cuda.empty_cache()` and `gc.collect()` between
training runs. Consider a `forge gpu clear` command. The `estimate_resources()`
method should be accurate enough to warn users before OOM.

### 7.2 Backend Check Performance at CLI Startup

As noted in section 2.2, `_discover_backends()` is called on import of
`forgeml.backends`. Currently this imports all backend modules:
```python
def _discover_backends():
    from forgeml.backends.trl import TRLDPOBackend, TRLSFTBackend
    from forgeml.backends.unsloth import UnslothBackend
```

With 8+ backends, this will import `timm`, `ultralytics`, `diffusers`,
`sentence_transformers` etc. at CLI startup -- even for commands like
`forge hardware` that do not need them.

**Risk**: `forge --help` takes 10+ seconds.

**Recommendation**: Backend discovery must remain lazy. Only import backend
modules when they are actually needed. Use `importlib.util.find_spec()` for
the fast `check_requirements()` path.

---

## 8. Suggested Edge Case Tests

### 8.1 Config Backwards Compatibility
- Test that all Phase 1 sample configs (`configs/samples/`, `configs/templates/`)
  still load and validate after Phase 2 config model changes
- Test that Phase 1 configs with no vision/eval/hub sections pass validation
- Test that unknown modality in task type gives a helpful error

### 8.2 Backend Registry Stress Tests
- Test that `get_for_task("vision/classification")` works after registering
  a vision backend
- Test priority ordering when multiple backends support the same task
- Test `check_requirements()` performance (should complete in <100ms per backend)
- Test that backends for uninstalled packages return `False` without importing
  the package

### 8.3 Data Pipeline Tests
- Test loading a COCO-format JSON annotation file
- Test loading an image directory with corrupt images (truncated JPEG)
- Test loading a dataset with mixed image formats (JPEG + PNG + WebP)
- Test loading a very large image (10000x10000) -- should it resize or error?
- Test DPO dataset where `chosen` and `rejected` are identical (degenerate case)
- Test embedding dataset format (pairs of sentences with similarity scores)

### 8.4 GGUF Eval Tests
- Test `forge eval gguf-perplexity` with a truncated GGUF file (should fail gracefully)
- Test eval with mismatched tokenizer (model says LLaMA, tokenizer is Mistral)
- Test eval timeout handling (model too large for available RAM)
- Test `gguf-compare` with models of different architectures (should warn user)

### 8.5 Hub Publishing Tests
- Test publish with expired token
- Test publish with read-only token
- Test publish to existing repository (should ask for confirmation)
- Test publish with network interruption mid-upload (resume?)
- Test publish of GGUF files alongside HF model (multi-format upload)

### 8.6 ONNX Export Tests
- Test ONNX export of a model with custom attention (should fail with clear error)
- Test ONNX export of quantized model (should error, not silently produce garbage)
- Test ONNX validation step (compare PyTorch vs ONNX output)
- Test ONNX export with different opset versions

### 8.7 Error Handling Tests
- Test training with 0 GPU memory available (mock torch.cuda.mem_get_info)
- Test training with corrupted checkpoint (resume from bad checkpoint)
- Test config with AGPL backend and --check-license flag
- Test all new CLI commands with --help (should not import heavy packages)

---

## 9. What Could Break in Existing Phase 1 Functionality

### 9.1 Import Side Effects
Adding new backend modules to `_discover_backends()` may trigger import errors
if optional packages are not installed. The current code does NOT guard against
this -- it imports all backend modules unconditionally at `backends/__init__.py`
import time. If any new backend module has a top-level import that fails,
ALL backends become unavailable.

**Fix**: Wrap new backend imports in `_discover_backends()` with try/except.

### 9.2 DataFormat Enum Extension
Adding new values to `DataFormat` (e.g., `COCO`, `IMAGEFOLDER`) will work
from an enum perspective, but `_FORMAT_PROCESSORS` and `_COLUMN_MAPPINGS`
dicts must be updated simultaneously. Missing entries will cause `KeyError`
at runtime rather than a helpful error.

**Fix**: Add a validator in `process_dataset()` that checks for missing
processor entries before dispatching.

### 9.3 Rich Callback Assumptions
`RichProgressCallback` and `RichTrainingSummaryCallback` assume HuggingFace
`Trainer`-style callbacks. Vision backends using `timm` or `ultralytics` have
their own training loops and callback systems (YOLO uses its own `Callback`
protocol). These Rich callbacks cannot be reused directly.

**Fix**: Create modality-agnostic progress reporting that adapts to different
training loop styles. The `TrainingCallback` protocol in `callbacks.py` is
generic enough, but the Rich implementation (`rich_callback.py`) imports
`TrainerCallback` from transformers directly.

### 9.4 Signal Handler Chain
`train.py` installs a SIGINT handler. `converter.py` also installs a SIGINT
handler. If training triggers a post-train GGUF conversion (as in the
auto-export workflow), the signal handlers will interfere with each other.

**Fix**: Use a signal handler stack or context manager pattern.

---

## 10. Alternative Approaches to Consider

### 10.1 Plugin Architecture Instead of Monolith
Rather than adding all backends to forgeml core, consider a plugin system:
- `forgeml-vision` package with timm/ultralytics/diffusers backends
- `forgeml-eval` package with lm-eval-harness integration
- `forgeml-hub` package with publishing tools

This keeps the core package small, avoids dependency conflicts, and lets
each plugin evolve independently.

### 10.2 Delegate to Existing CLIs
For Ultralytics and lm-eval-harness, these tools have excellent CLIs already.
Rather than wrapping them in Python, ForgeML could generate config files and
invoke them as subprocesses (similar to how llama.cpp is handled). This avoids
import conflicts and license contamination.

### 10.3 Defer Image Generation
DreamBooth and Stable Diffusion LoRA finetuning are the most complex features
in Phase 2 (diffusion model training, VAE, text encoder freezing, prior
preservation loss). They also serve a very different user base than LLM
practitioners. Consider deferring to Phase 3.

---

## 11. Summary of Recommendations

| Priority | Issue | Recommendation |
|----------|-------|---------------|
| CRITICAL | Scope too large | Split into Phase 2a (text) and 2b (vision) |
| CRITICAL | BaseBackend is LLM-only | Add VisionBackend, EmbeddingBackend ABCs |
| CRITICAL | Config schema breaking changes | Keep Phase 1 schema, extend it |
| CRITICAL | Ultralytics AGPL-3.0 | Drop or subprocess-isolate Ultralytics |
| HIGH | Data pipeline is text-only | Create parallel vision data module |
| HIGH | Backend registry hardcoded priority | Group by modality, lazy check |
| HIGH | Backend validator hardcoded | Make dynamic from registry |
| HIGH | GGUF eval error handling | Add file integrity checks |
| HIGH | Hub auth failure modes | Use huggingface_hub API properly |
| HIGH | ONNX export fragility | Always validate exports |
| MEDIUM | trust_remote_code security | Add security warnings |
| MEDIUM | Path validation rejects spaces | Fix regex or remove it |
| MEDIUM | GPU memory between runs | Add cache clearing |
| MEDIUM | CLI startup time with backends | Keep discovery lazy |
| MEDIUM | Signal handler conflicts | Use context manager pattern |
| LOW | Test coverage gaps | Add 30+ edge case tests (section 8) |
| LOW | Plugin architecture | Consider for Phase 3+ |

---

## 12. The One Question That Matters

**Who is the Phase 2 user, and what is their first command?**

- If the user is an LLM practitioner who wants PPO/KTO: they already have Phase 1
  installed and want to change `task.type` from `text/dpo` to `text/kto`. This is
  a small delta on existing infrastructure.
- If the user is a CV engineer who wants YOLO training: they need an entirely new
  data pipeline, CLI surface, and mental model. They will not have used Phase 1.

These are fundamentally different users with different needs. Trying to serve
both in one release means neither gets a polished experience. Phase 2a (extended
text) serves the existing user base with incremental improvements. Phase 2b
(vision) is a new product launch that deserves its own focus.
