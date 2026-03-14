# ForgeML Phase 3 Technical Architecture

## Audio, Multimodal, Classical ML, Data Pipeline, Hyperparameter Search, and Pipeline Runner

---

## 1. Architecture Overview

Phase 3 extends ForgeML's backend abstraction layer with three new modality-specific base classes (`AudioBackend`, `MultimodalBackend`, `TabularBackend`) and their concrete implementations, plus cross-cutting infrastructure for hyperparameter search (Optuna), data quality (Cleanlab), data versioning (DVC), data augmentation, and a DAG-based pipeline runner.

### 1.1 Extension Strategy

The existing system provides clean extension points:

- **Backend base classes** (`src/forgeml/backends/base.py`): `BaseBackend` -> `LLMBackend`, `VisionBackend`. Phase 3 adds `AudioBackend`, `MultimodalBackend`, `TabularBackend` in the same file.
- **Backend registry** (`src/forgeml/backends/registry.py`): Auto-discovery via `pkgutil.iter_modules()`. New backends self-register with `register_backend()` at module level. The `_MODALITY_PRIORITY` dict gains `"audio"`, `"multimodal"`, and `"tabular"` entries.
- **Task types** (`src/forgeml/tasks/types.py`): `Modality` enum already has `AUDIO` and `MULTIMODAL`. Phase 3 adds `TABULAR`. New task registration modules (`audio.py`, `multimodal.py`, `tabular.py`) follow the `text.py`/`vision.py` pattern.
- **Config models** (`src/forgeml/config/models.py`): New Pydantic sub-models for audio/multimodal/tabular-specific fields, plus `OptunaConfig`, `PipelineConfig`, `AugmentationConfig`. The root `ForgeConfig` gains optional sections.
- **Data loaders** (`src/forgeml/data/`): New `audio_loader.py`, `tabular_loader.py`, `multimodal_loader.py` alongside existing `loader.py` and `vision_loader.py`.
- **CLI commands** (`src/forgeml/cli/train.py`): New `train_audio()`, `train_multimodal()`, `train_ml()` commands in the `train_app` Typer group. New `forge run` command in a separate module.

### 1.2 Dependency Isolation

All Phase 3 dependencies are optional extras in `pyproject.toml`. No new hard dependencies are added to the base package. Heavy imports (torch, transformers, whisper, sklearn, xgboost, lightgbm, catboost, prophet, optuna, dvc, cleanlab, albumentations, audiomentations, nlpaug) remain lazy-loaded per existing convention.

### 1.3 Backward Compatibility

- All existing backends, task types, configs, and CLI commands remain unchanged.
- The `ForgeConfig` root model gains new optional fields with `None` defaults; existing YAML configs parse without modification.
- The `Modality` enum gains `TABULAR`; existing `TEXT`, `VISION`, `AUDIO`, `MULTIMODAL` are untouched.

---

## 2. New Backend Classes

### 2.1 AudioBackend ABC

```python
# In src/forgeml/backends/base.py

class AudioBackend(BaseBackend):
    """Extended base class for audio-specific backends.

    Provides audio-specific methods: transcribe (for ASR backends)
    and synthesize (for TTS backends). Not all subclasses need both;
    ASR backends implement transcribe, TTS backends implement synthesize.
    """

    def transcribe(self, model_path: str, audio_path: str) -> str:
        """Transcribe audio to text (ASR backends only).

        Args:
            model_path: Path to the trained model.
            audio_path: Path to the audio file.

        Returns:
            Transcribed text string.

        Raises:
            NotImplementedError: If the backend does not support ASR.
        """
        raise NotImplementedError(f"{self.name} does not support transcription.")

    def synthesize(self, model_path: str, text: str, output_path: str) -> str:
        """Synthesize audio from text (TTS backends only).

        Args:
            model_path: Path to the trained model.
            text: Text to synthesize.
            output_path: Path to save the generated audio.

        Returns:
            Path to the generated audio file.

        Raises:
            NotImplementedError: If the backend does not support TTS.
        """
        raise NotImplementedError(f"{self.name} does not support synthesis.")
```

**Design rationale**: `transcribe()` and `synthesize()` are non-abstract with `NotImplementedError` defaults because ASR and TTS backends only implement one. This avoids forcing ASR backends to stub out `synthesize()` and vice versa. `export_onnx()` is not included because audio model export paths vary significantly between Whisper (via optimum) and TTS (model-specific).

### 2.2 MultimodalBackend ABC

```python
# In src/forgeml/backends/base.py

class MultimodalBackend(BaseBackend):
    """Extended base class for multimodal backends (VLM, ALM, etc).

    Provides infer() for mixed-input inference (image + text, audio + text).
    Extends with export_gguf_vision() for GGUF vision model export.
    """

    @abstractmethod
    def infer(
        self,
        model_path: str,
        inputs: dict[str, Any],
    ) -> Any:
        """Run inference with mixed inputs.

        Args:
            model_path: Path to the trained model.
            inputs: Dict with modality-specific keys, e.g.,
                    {"image": "path/to/image.jpg", "text": "What is this?"}

        Returns:
            Model output (text response, logits, etc.)
        """

    def export_gguf_vision(
        self,
        model_path: str,
        output_dir: str,
    ) -> tuple[str, str]:
        """Export VLM to GGUF format with separate mmproj.

        Args:
            model_path: Path to the trained model.
            output_dir: Output directory for GGUF files.

        Returns:
            Tuple of (model_gguf_path, mmproj_gguf_path).

        Raises:
            NotImplementedError: If backend does not support GGUF export.
        """
        raise NotImplementedError(f"{self.name} does not support GGUF vision export.")
```

### 2.3 TabularBackend ABC

```python
# In src/forgeml/backends/base.py

class TabularBackend(BaseBackend):
    """Extended base class for classical ML / tabular backends.

    Unlike deep learning backends, tabular backends:
    - Do not use LoRA or gradient-based training (most are tree-based).
    - Produce sklearn-compatible model artifacts (.pkl, .json, .cbm).
    - Support feature importance extraction.
    - Support predict() for inference without a server.
    """

    @abstractmethod
    def predict(self, model_path: str, data: Any) -> Any:
        """Run prediction on tabular data.

        Args:
            model_path: Path to the saved model artifact.
            data: Input data (DataFrame, ndarray, or path to CSV/Parquet).

        Returns:
            Predictions (ndarray or DataFrame).
        """

    @abstractmethod
    def get_feature_importance(self, model_path: str) -> dict[str, float]:
        """Extract feature importance from a trained model.

        Args:
            model_path: Path to the saved model artifact.

        Returns:
            Dict mapping feature names to importance scores.
        """

    def export_onnx(self, model_path: str, output_path: str) -> str:
        """Export model to ONNX format (optional, not all backends support).

        Args:
            model_path: Path to the saved model.
            output_path: Path for the ONNX output.

        Returns:
            Path to the exported ONNX file.
        """
        raise NotImplementedError(f"{self.name} does not support ONNX export.")
```

**Design rationale**: `predict()` and `get_feature_importance()` are abstract because every tabular backend can provide both. `export_onnx()` is optional because sklearn needs sklearn-onnx, XGBoost has native support, and Prophet has no ONNX path.

### 2.4 Concrete Backend Implementations

#### 2.4.1 WhisperBackend (AudioBackend) - `src/forgeml/backends/whisper.py`

- Wraps HuggingFace `transformers` Whisper fine-tuning via `Seq2SeqTrainer`.
- Uses `WhisperProcessor`, `WhisperForConditionalGeneration`.
- Supports Common Voice, LibriSpeech, custom audio datasets.
- Integrates with `RichProgressCallback` (HF Trainer compatible).
- `transcribe()` uses `pipeline("automatic-speech-recognition")`.
- Supported tasks: `["audio/asr"]`.
- Requirements: `torch`, `transformers`, `datasets`, `librosa`, `soundfile`.

```python
class WhisperBackend(AudioBackend):
    name = "whisper"
    supported_tasks = ["audio/asr"]

    def train(self, config, dataset, callbacks=None, log_file=None,
              quiet=False, run_id=None) -> TrainResult:
        # 1. Load WhisperProcessor and WhisperForConditionalGeneration
        # 2. Build Seq2SeqTrainingArguments from config
        # 3. Create Seq2SeqTrainer with compute_metrics (WER)
        # 4. Attach RichProgressCallback
        # 5. Run trainer.train()
        # 6. Return TrainResult
        ...

    def transcribe(self, model_path, audio_path) -> str:
        # Use transformers pipeline
        ...
```

#### 2.4.2 CoquiTTSBackend (AudioBackend) - `src/forgeml/backends/coqui_tts.py`

- Wraps Coqui TTS training via its `Trainer` class.
- Uses custom training loop with `ForgeProgressDisplay`.
- Supports VITS, Tacotron2, GlowTTS architectures.
- `synthesize()` generates audio from text.
- Supported tasks: `["audio/tts"]`.
- Requirements: `TTS` (coqui-tts package).

```python
class CoquiTTSBackend(AudioBackend):
    name = "coqui-tts"
    supported_tasks = ["audio/tts"]

    def train(self, config, dataset, ...) -> TrainResult:
        # 1. Load TTS config and model
        # 2. Set up Coqui's Trainer
        # 3. Run training with ForgeProgressDisplay
        # 4. Return TrainResult
        ...

    def synthesize(self, model_path, text, output_path) -> str:
        # Load model, generate audio, save to output_path
        ...
```

#### 2.4.3 AudioClassificationBackend (AudioBackend) - `src/forgeml/backends/audio_classification.py`

- Wraps HF `AutoModelForAudioClassification` with HF Trainer.
- Uses `Wav2Vec2FeatureExtractor` or `AutoFeatureExtractor`.
- Supported tasks: `["audio/classification"]`.
- Requirements: `torch`, `transformers`, `datasets`, `librosa`.

#### 2.4.4 LLaVABackend (MultimodalBackend) - `src/forgeml/backends/llava.py`

- Wraps HF `LlavaForConditionalGeneration` fine-tuning via HF Trainer.
- Handles mixed image+text conversation data loading.
- Supports LoRA via PEFT (targets LLM projection layers).
- `infer()` accepts `{"image": path, "text": prompt}`.
- `export_gguf_vision()` delegates to llama.cpp `convert_hf_to_gguf.py` with `--mmproj`.
- Supported tasks: `["multimodal/vlm"]`.
- Requirements: `torch`, `transformers`, `peft`, `Pillow`.

```python
class LLaVABackend(MultimodalBackend):
    name = "llava"
    supported_tasks = ["multimodal/vlm"]

    def train(self, config, dataset, ...) -> TrainResult:
        # 1. Load LlavaForConditionalGeneration + LlavaProcessor
        # 2. Apply LoRA to LLM layers (optionally to vision projector)
        # 3. Build conversation dataset with image preprocessing
        # 4. Train with HF Trainer + RichProgressCallback
        # 5. Return TrainResult
        ...

    def infer(self, model_path, inputs) -> Any:
        # Load model, process image+text, generate response
        ...

    def export_gguf_vision(self, model_path, output_dir) -> tuple[str, str]:
        # 1. Merge LoRA if applicable
        # 2. Call llama.cpp convert_hf_to_gguf.py for the LLM
        # 3. Extract and convert mmproj (vision projector) to GGUF
        # 4. Return (model.gguf, mmproj.gguf)
        ...
```

#### 2.4.5 SklearnBackend (TabularBackend) - `src/forgeml/backends/sklearn_backend.py`

- Wraps scikit-learn classifiers, regressors, clustering, anomaly detection.
- Model selection via `config.model.name` (e.g., `"RandomForestClassifier"`, `"GradientBoostingRegressor"`, `"KMeans"`, `"IsolationForest"`).
- Saves models via `joblib.dump()`.
- ONNX export via `skl2onnx`.
- Supported tasks: `["tabular/classification", "tabular/regression", "tabular/clustering", "tabular/anomaly_detection"]`.
- Requirements: `scikit-learn`, `joblib`.

```python
class SklearnBackend(TabularBackend):
    name = "sklearn"
    supported_tasks = [
        "tabular/classification",
        "tabular/regression",
        "tabular/clustering",
        "tabular/anomaly_detection",
    ]

    def train(self, config, dataset, ...) -> TrainResult:
        # 1. Load data as pandas DataFrame
        # 2. Split features/target based on config.dataset.columns
        # 3. Instantiate sklearn model by name with hyperparams
        # 4. Apply preprocessing pipeline (StandardScaler, etc.)
        # 5. Fit model
        # 6. Save with joblib
        # 7. Compute metrics (accuracy, F1, silhouette, etc.)
        # 8. Return TrainResult
        ...

    def predict(self, model_path, data):
        # joblib.load() + model.predict()
        ...

    def get_feature_importance(self, model_path):
        # Extract from model.feature_importances_ or model.coef_
        ...

    def export_onnx(self, model_path, output_path):
        # Use skl2onnx.convert_sklearn()
        ...
```

#### 2.4.6 XGBoostBackend (TabularBackend) - `src/forgeml/backends/xgboost_backend.py`

- Wraps `xgboost.XGBClassifier`, `XGBRegressor`.
- Supports GPU training (`tree_method="gpu_hist"`).
- Native ONNX export via `xgboost.save_model()` + onnxmltools.
- Supported tasks: `["tabular/classification", "tabular/regression"]`.
- Requirements: `xgboost`.

#### 2.4.7 LightGBMBackend (TabularBackend) - `src/forgeml/backends/lightgbm_backend.py`

- Wraps `lightgbm.LGBMClassifier`, `LGBMRegressor`.
- Supports GPU training (`device="gpu"`).
- Supported tasks: `["tabular/classification", "tabular/regression"]`.
- Requirements: `lightgbm`.

#### 2.4.8 CatBoostBackend (TabularBackend) - `src/forgeml/backends/catboost_backend.py`

- Wraps `catboost.CatBoostClassifier`, `CatBoostRegressor`.
- Native categorical feature handling (no one-hot encoding needed).
- GPU support via `task_type="GPU"`.
- Supported tasks: `["tabular/classification", "tabular/regression"]`.
- Requirements: `catboost`.

#### 2.4.9 ProphetBackend (TabularBackend) - `src/forgeml/backends/prophet_backend.py`

- Wraps `prophet.Prophet` for time series forecasting.
- Supports additional regressors, holidays, seasonality configuration.
- Cross-validation via `prophet.diagnostics.cross_validation()`.
- Supported tasks: `["tabular/time_series"]`.
- Requirements: `prophet`.

```python
class ProphetBackend(TabularBackend):
    name = "prophet"
    supported_tasks = ["tabular/time_series"]

    def train(self, config, dataset, ...) -> TrainResult:
        # 1. Load DataFrame with ds (date) and y (target) columns
        # 2. Configure Prophet from config (seasonality, changepoints, regressors)
        # 3. Fit model
        # 4. Cross-validate for metrics
        # 5. Save model with joblib
        # 6. Return TrainResult with MAE, RMSE, MAPE
        ...

    def predict(self, model_path, data):
        # Load model, call model.predict(future_df)
        ...

    def get_feature_importance(self, model_path):
        # Return regressor coefficients + seasonality component magnitudes
        ...
```

---

## 3. Task Type Extensions

### 3.1 New Modality Enum Value

```python
# In src/forgeml/tasks/types.py - add to existing Modality enum
class Modality(str, Enum):
    TEXT = "text"
    VISION = "vision"
    AUDIO = "audio"
    MULTIMODAL = "multimodal"
    TABULAR = "tabular"  # NEW
```

Also add aliases to `_MODALITY_ALIASES`:
```python
_MODALITY_ALIASES: dict[str, str] = {
    "image": "vision",
    "img": "vision",
    "visual": "vision",
    "speech": "audio",      # NEW
    "sound": "audio",       # NEW
    "classical": "tabular", # NEW
    "ml": "tabular",        # NEW
    "table": "tabular",     # NEW
}
```

### 3.2 Audio Task Registrations - `src/forgeml/tasks/audio.py`

```python
# audio/asr
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="asr"),
    description="Automatic speech recognition fine-tuning (Whisper).",
    default_backend="whisper",
    supported_formats=("common_voice", "librispeech", "custom_audio"),
))

# audio/tts
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="tts"),
    description="Text-to-speech fine-tuning (Coqui TTS).",
    default_backend="coqui-tts",
    supported_formats=("ljspeech", "vctk", "custom_tts"),
))

# audio/classification
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="classification"),
    description="Audio event classification fine-tuning.",
    default_backend="audio-classification",
    supported_formats=("audio_folder", "hf_audio"),
))
```

### 3.3 Multimodal Task Registrations - `src/forgeml/tasks/multimodal.py`

```python
# multimodal/vlm
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.MULTIMODAL, subtask="vlm"),
    description="Vision-language model fine-tuning (LLaVA-style).",
    default_backend="llava",
    supported_formats=("llava", "sharegpt_vision", "custom_vlm"),
))
```

### 3.4 Tabular Task Registrations - `src/forgeml/tasks/tabular.py`

```python
# tabular/classification
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TABULAR, subtask="classification"),
    description="Tabular classification (sklearn, XGBoost, LightGBM, CatBoost).",
    default_backend="sklearn",
    supported_formats=("csv", "parquet", "tsv"),
))

# tabular/regression
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TABULAR, subtask="regression"),
    description="Tabular regression.",
    default_backend="sklearn",
    supported_formats=("csv", "parquet", "tsv"),
))

# tabular/clustering
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TABULAR, subtask="clustering"),
    description="Unsupervised clustering.",
    default_backend="sklearn",
    supported_formats=("csv", "parquet", "tsv"),
))

# tabular/anomaly_detection
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TABULAR, subtask="anomaly_detection"),
    description="Anomaly / outlier detection.",
    default_backend="sklearn",
    supported_formats=("csv", "parquet", "tsv"),
))

# tabular/time_series
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.TABULAR, subtask="time_series"),
    description="Time-series forecasting (Prophet, XGBoost with lag features).",
    default_backend="prophet",
    supported_formats=("csv", "parquet"),
))
```

### 3.5 Backend Registry Updates

In `src/forgeml/backends/registry.py`, extend `_MODALITY_PRIORITY`:

```python
_MODALITY_PRIORITY: dict[str, list[str]] = {
    "text": [
        "unsloth", "trl", "trl-dpo", "trl-ppo", "trl-kto",
        "trl-orpo", "sentence-transformers",
    ],
    "vision": [
        "vision-classification", "ultralytics", "diffusers",
    ],
    "audio": [                               # NEW
        "whisper", "coqui-tts", "audio-classification",
    ],
    "multimodal": [                           # NEW
        "llava",
    ],
    "tabular": [                              # NEW
        "sklearn", "xgboost", "lightgbm", "catboost", "prophet",
    ],
}
```

Also extend `_hints` in `get_for_task()`:

```python
_hints: dict[str, str] = {
    # existing...
    "audio/asr": "pip install 'forgeml\\[audio]'",
    "audio/tts": "pip install 'forgeml\\[tts]'",
    "audio/classification": "pip install 'forgeml\\[audio]'",
    "multimodal/vlm": "pip install 'forgeml\\[multimodal]'",
    "tabular/classification": "pip install 'forgeml\\[tabular]'",
    "tabular/regression": "pip install 'forgeml\\[tabular]'",
    "tabular/clustering": "pip install 'forgeml\\[tabular]'",
    "tabular/anomaly_detection": "pip install 'forgeml\\[tabular]'",
    "tabular/time_series": "pip install 'forgeml\\[timeseries]'",
}
```

---

## 4. Config Schema Design

### 4.1 New Pydantic Models

All new config models are added to `src/forgeml/config/models.py`:

```python
class AudioConfig(BaseModel):
    """Audio-specific configuration."""
    model_config = ConfigDict(extra="forbid")

    sample_rate: int = 16000
    max_duration_seconds: float = 30.0
    min_duration_seconds: float = 0.5
    language: str | None = None       # For Whisper: "en", "ar", etc.
    task_type: str = "transcribe"     # "transcribe" or "translate"
    generation_max_length: int = 225  # For Whisper decoding

    @field_validator("sample_rate")
    @classmethod
    def validate_sample_rate(cls, v: int) -> int:
        if v not in (8000, 16000, 22050, 44100, 48000):
            raise ValueError(f"Unsupported sample_rate: {v}. Common rates: 8000, 16000, 22050, 44100, 48000.")
        return v


class MultimodalConfig(BaseModel):
    """Multimodal-specific configuration."""
    model_config = ConfigDict(extra="forbid")

    vision_tower: str | None = None   # CLIP model for VLM
    freeze_vision: bool = True
    freeze_llm: bool = False
    image_size: list[int] = [336, 336]
    image_aspect_ratio: str = "pad"   # "pad", "resize", "anyres"

    @field_validator("image_size")
    @classmethod
    def validate_image_size(cls, v: list[int]) -> list[int]:
        if len(v) != 2 or any(s <= 0 for s in v):
            raise ValueError(f"image_size must be [height, width] with positive values, got {v}.")
        return v


class TabularConfig(BaseModel):
    """Tabular/classical ML-specific configuration."""
    model_config = ConfigDict(extra="forbid")

    target_column: str | None = None
    feature_columns: list[str] | None = None  # None = use all except target
    categorical_columns: list[str] | None = None
    date_column: str | None = None            # For time series
    preprocessing: str = "auto"               # "auto", "standard", "minmax", "none"
    cross_validation: int | None = None       # Number of CV folds

    # Time-series specific
    seasonality_mode: str | None = None       # "additive" or "multiplicative"
    changepoint_prior_scale: float | None = None
    add_regressors: list[str] | None = None
    forecast_horizon: int | None = None

    # Tree-specific hyperparams (passed through to backend)
    hyperparams: dict[str, Any] | None = None


class AugmentationConfig(BaseModel):
    """Data augmentation configuration (cross-modality)."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False

    # Vision augmentation (Albumentations)
    vision: dict[str, Any] | None = None
    # Example: {"horizontal_flip": true, "random_crop": true, "color_jitter": 0.3}

    # Audio augmentation (audiomentations)
    audio: dict[str, Any] | None = None
    # Example: {"noise": true, "speed_perturb": [0.9, 1.1], "volume_perturb": [-6, 6]}

    # Text augmentation (nlpaug)
    text: dict[str, Any] | None = None
    # Example: {"back_translation": true, "synonym_replace": 0.1}


class OptunaConfig(BaseModel):
    """Optuna hyperparameter search configuration."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    n_trials: int = 20
    direction: str = "minimize"  # "minimize" or "maximize"
    metric: str = "eval_loss"    # Metric to optimize
    timeout: int | None = None   # Timeout in seconds
    pruner: str = "median"       # "median", "hyperband", "none"

    # Search space defined per-parameter as {name: {type, low, high, ...}}
    search_space: dict[str, dict[str, Any]] | None = None

    @field_validator("direction")
    @classmethod
    def validate_direction(cls, v: str) -> str:
        if v not in ("minimize", "maximize"):
            raise ValueError(f"direction must be 'minimize' or 'maximize', got '{v}'.")
        return v

    @field_validator("n_trials")
    @classmethod
    def validate_n_trials(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"n_trials must be positive, got {v}.")
        return v
```

### 4.2 ForgeConfig Root Model Extensions

```python
class ForgeConfig(BaseModel):
    # ... existing fields unchanged ...

    # Phase 3 additions (all optional)
    audio: AudioConfig | None = None
    multimodal: MultimodalConfig | None = None
    tabular: TabularConfig | None = None
    augmentation: AugmentationConfig | None = None
    optuna: OptunaConfig | None = None
```

### 4.3 Config Defaults for New Task Types

In `src/forgeml/config/defaults.py`, add to `_TASK_DEFAULTS`:

```python
# Audio defaults
"audio/asr": {
    "dataset": {"format": "common_voice"},
    "training": {
        "epochs": 5,
        "batch_size": 8,
        "learning_rate": 1e-5,
        "warmup_steps": 500,
    },
    "lora": {"enabled": False},
    "audio": {
        "sample_rate": 16000,
        "max_duration_seconds": 30.0,
        "language": None,
        "task_type": "transcribe",
    },
},
"audio/tts": {
    "dataset": {"format": "ljspeech"},
    "training": {
        "epochs": 100,
        "batch_size": 16,
        "learning_rate": 1e-4,
    },
    "lora": {"enabled": False},
    "audio": {
        "sample_rate": 22050,
    },
},
"audio/classification": {
    "dataset": {"format": "audio_folder"},
    "training": {
        "epochs": 10,
        "batch_size": 16,
        "learning_rate": 3e-5,
    },
    "lora": {"enabled": False},
    "audio": {
        "sample_rate": 16000,
        "max_duration_seconds": 10.0,
    },
},

# Multimodal defaults
"multimodal/vlm": {
    "dataset": {"format": "llava"},
    "training": {
        "epochs": 3,
        "batch_size": 2,
        "learning_rate": 2e-5,
        "gradient_accumulation_steps": 8,
    },
    "lora": {
        "enabled": True,
        "rank": 32,
        "alpha": 64,
    },
    "multimodal": {
        "freeze_vision": True,
        "freeze_llm": False,
        "image_size": [336, 336],
    },
},

# Tabular defaults
"tabular/classification": {
    "dataset": {"format": "csv"},
    "training": {
        "epochs": 1,  # Not epoch-based for classical ML, but used for iteration count
        "batch_size": 1,
    },
    "lora": {"enabled": False},
},
"tabular/regression": {
    "dataset": {"format": "csv"},
    "training": {"epochs": 1, "batch_size": 1},
    "lora": {"enabled": False},
},
"tabular/clustering": {
    "dataset": {"format": "csv"},
    "training": {"epochs": 1, "batch_size": 1},
    "lora": {"enabled": False},
},
"tabular/anomaly_detection": {
    "dataset": {"format": "csv"},
    "training": {"epochs": 1, "batch_size": 1},
    "lora": {"enabled": False},
},
"tabular/time_series": {
    "dataset": {"format": "csv"},
    "training": {"epochs": 1, "batch_size": 1},
    "lora": {"enabled": False},
},
```

### 4.4 Backend Validator Updates

In `_get_registered_backend_names()` fallback set, add:

```python
return {
    # existing...
    "whisper", "coqui-tts", "audio-classification",
    "llava",
    "sklearn", "xgboost", "lightgbm", "catboost", "prophet",
}
```

---

## 5. Data Pipeline Extensions

### 5.1 Audio Data Loader - `src/forgeml/data/audio_loader.py`

```python
class AudioLoader:
    """Load and preprocess audio datasets.

    Supports:
    - HuggingFace Hub audio datasets (Common Voice, LibriSpeech, etc.)
    - Local audio files organized in folders
    - Audio formats: wav, mp3, flac, ogg

    Handles resampling, duration filtering, and chunking.
    """

    def load_audio_data(
        self,
        path: str | None = None,
        name: str | None = None,
        subset: str | None = None,
        split: str = "train",
        sample_rate: int = 16000,
        max_duration: float = 30.0,
        min_duration: float = 0.5,
        max_samples: int | None = None,
    ) -> dict[str, Any]:
        """Load audio dataset.

        Returns:
            Dict with keys:
            - "dataset": HuggingFace Dataset with "audio" and "text"/"label" columns
            - "stats": AudioDatasetStats dataclass
            - "sample_rate": int
        """
        ...

    def _resample(self, audio_array, orig_sr, target_sr):
        """Resample audio to target sample rate using librosa."""
        ...

    def _filter_duration(self, dataset, min_dur, max_dur, sample_rate):
        """Filter out audio samples outside duration bounds."""
        ...
```

**Data flow for ASR**: HF dataset -> resample to 16kHz -> filter by duration -> extract features via WhisperProcessor -> train.

**Data flow for TTS**: Local LJSpeech-format directory -> load audio + transcripts -> resample -> train.

### 5.2 Tabular Data Loader - `src/forgeml/data/tabular_loader.py`

```python
class TabularLoader:
    """Load and preprocess tabular datasets.

    Supports: CSV, Parquet, TSV, Feather, Arrow.
    Handles feature engineering for time series.
    """

    def load_tabular_data(
        self,
        path: str | None = None,
        name: str | None = None,
        config: DatasetConfig | None = None,
        tabular_config: TabularConfig | None = None,
    ) -> dict[str, Any]:
        """Load tabular dataset as pandas DataFrame.

        Returns:
            Dict with keys:
            - "X_train": DataFrame of features
            - "y_train": Series of target values (or None for clustering)
            - "X_val": optional validation features
            - "y_val": optional validation target
            - "X_test": optional test features
            - "y_test": optional test target
            - "feature_names": list of feature column names
            - "categorical_features": list of categorical column names
            - "stats": TabularDatasetStats
        """
        ...

    def _auto_detect_types(self, df):
        """Auto-detect categorical vs numeric columns."""
        ...

    def _apply_preprocessing(self, df, method, feature_names):
        """Apply StandardScaler, MinMaxScaler, or auto preprocessing."""
        ...

    def _create_time_series_features(self, df, config):
        """Generate lag features, rolling windows, date features."""
        ...

    def _temporal_split(self, df, date_column, test_size):
        """Split time series data respecting temporal order."""
        ...
```

### 5.3 Multimodal Data Loader - `src/forgeml/data/multimodal_loader.py`

```python
class MultimodalLoader:
    """Load mixed-input datasets for VLM training.

    Handles image + text conversation data in LLaVA format.
    """

    def load_vlm_data(
        self,
        path: str | None = None,
        name: str | None = None,
        image_dir: str | None = None,
        split: str = "train",
        max_samples: int | None = None,
    ) -> dict[str, Any]:
        """Load VLM dataset.

        Expected LLaVA format:
        [
            {
                "image": "path/to/image.jpg",
                "conversations": [
                    {"from": "human", "value": "<image>\nDescribe this image."},
                    {"from": "gpt", "value": "This image shows..."}
                ]
            }
        ]

        Returns:
            Dict with keys:
            - "dataset": list of conversation dicts with resolved image paths
            - "image_dir": base directory for images
            - "stats": VLMDatasetStats
        """
        ...
```

### 5.4 Data Augmentation Pipeline - `src/forgeml/data/augmentation.py`

```python
class AugmentationPipeline:
    """Modality-aware data augmentation.

    Delegates to:
    - Albumentations for vision (images)
    - audiomentations for audio
    - nlpaug for text
    """

    def __init__(self, config: AugmentationConfig):
        self.config = config

    def augment_vision(self, image_paths: list[str], config: dict) -> list[str]:
        """Apply vision augmentations and return augmented image paths.

        Supported transforms: horizontal_flip, vertical_flip, random_crop,
        color_jitter, random_rotation, gaussian_blur, normalize.
        """
        ...

    def augment_audio(self, audio_array, sample_rate: int, config: dict):
        """Apply audio augmentations.

        Supported transforms: AddGaussianNoise, TimeStretch,
        PitchShift, Shift, Gain, ClippingDistortion.
        """
        ...

    def augment_text(self, texts: list[str], config: dict) -> list[str]:
        """Apply text augmentations.

        Supported transforms: back_translation, synonym_replace,
        random_insertion, random_swap, random_deletion.
        """
        ...
```

### 5.5 Data Format Extensions

In `src/forgeml/data/formats.py`, add new formats:

```python
class DataFormat(str, enum.Enum):
    # ... existing formats ...

    # Audio formats
    COMMON_VOICE = "common_voice"
    LIBRISPEECH = "librispeech"
    CUSTOM_AUDIO = "custom_audio"
    LJSPEECH = "ljspeech"
    VCTK = "vctk"
    CUSTOM_TTS = "custom_tts"
    AUDIO_FOLDER = "audio_folder"
    HF_AUDIO = "hf_audio"

    # Multimodal formats
    LLAVA = "llava"
    SHAREGPT_VISION = "sharegpt_vision"
    CUSTOM_VLM = "custom_vlm"

    # Tabular formats (loaders handle these natively via pandas)
    CSV = "csv"
    PARQUET = "parquet"
    TSV = "tsv"
```

---

## 6. Evaluation Modules

### 6.1 Audio Evaluator (WER) - `src/forgeml/evaluation/audio.py`

```python
class AudioEvaluator(BaseEvaluator):
    """Evaluate ASR models using Word Error Rate (WER).

    Uses jiwer library for WER/CER computation.
    Optionally evaluates on a test split of the training dataset.
    """

    @property
    def name(self) -> str:
        return "audio-wer"

    def evaluate(self, model_path: str, **kwargs) -> EvalResult:
        """Evaluate ASR model on audio test data.

        kwargs:
            dataset: str - HF dataset name or local path
            split: str - dataset split to evaluate on
            language: str - language code for Whisper

        Metrics:
            wer: Word Error Rate (lower is better)
            cer: Character Error Rate
            num_samples: number of evaluated samples
        """
        # 1. Load model + processor
        # 2. Load test dataset
        # 3. Run inference on each sample
        # 4. Compute WER and CER using jiwer
        # 5. Return EvalResult
        ...
```

### 6.2 VLM Evaluator - `src/forgeml/evaluation/vlm.py`

```python
class VLMEvaluator(BaseEvaluator):
    """Evaluate vision-language models using VLMEvalKit.

    Supports benchmarks: MMBench, MMMU, SeedBench, MathVista, etc.
    Falls back to simple accuracy evaluation if VLMEvalKit is not installed.
    """

    @property
    def name(self) -> str:
        return "vlm-eval"

    def evaluate(self, model_path: str, **kwargs) -> EvalResult:
        """Evaluate VLM on multimodal benchmarks.

        kwargs:
            benchmarks: list[str] - benchmark names to run
            batch_size: int

        Metrics vary by benchmark (accuracy, F1, etc.)
        """
        ...
```

### 6.3 Classical ML Evaluator - `src/forgeml/evaluation/classical.py`

```python
class ClassicalMLEvaluator(BaseEvaluator):
    """Evaluate classical ML models with standard metrics.

    Classification: accuracy, precision, recall, F1, AUC-ROC, confusion matrix
    Regression: MAE, RMSE, MAPE, R-squared
    Clustering: silhouette score, calinski-harabasz, davies-bouldin
    Anomaly: precision, recall, F1 at various thresholds
    Time series: MAE, RMSE, MAPE, cross-validation scores
    """

    @property
    def name(self) -> str:
        return "classical-ml"

    def evaluate(self, model_path: str, **kwargs) -> EvalResult:
        """Evaluate classical ML model.

        kwargs:
            data_path: str - path to test data
            task_type: str - "classification", "regression", "clustering", etc.
            target_column: str - name of target column
        """
        ...
```

### 6.4 CLI Commands for New Evaluators

In `src/forgeml/cli/eval.py`:

```python
@eval_app.command("audio")
def eval_audio(model: str, dataset: str, split: str = "test", ...):
    """Evaluate audio model (WER for ASR, MOS for TTS)."""
    ...

@eval_app.command("multimodal")
def eval_multimodal(model: str, benchmarks: list[str], ...):
    """Evaluate VLM on multimodal benchmarks."""
    ...

@eval_app.command("ml")
def eval_ml(model: str, data: str, task_type: str, ...):
    """Evaluate classical ML model with standard metrics."""
    ...
```

---

## 7. Optuna Integration

### 7.1 Architecture

Optuna integration is a **cross-cutting wrapper** that sits between the CLI and the backend. It does not modify any existing backend. Instead, it wraps the `backend.train()` call in an Optuna objective function.

```
CLI command -> OptunaSearchRunner -> N trials -> backend.train() -> metrics -> Optuna study
```

### 7.2 OptunaSearchRunner - `src/forgeml/optuna/runner.py`

```python
class OptunaSearchRunner:
    """Hyperparameter search using Optuna.

    Wraps any backend's train() method in an Optuna study.
    Modifies config hyperparameters per trial based on search_space.
    Reports the optimization metric to Optuna for pruning.
    """

    def __init__(self, config: ForgeConfig, backend: BaseBackend):
        self.config = config
        self.backend = backend
        self.optuna_config = config.optuna

    def run(self, dataset: Any, callbacks: list | None = None) -> dict[str, Any]:
        """Run hyperparameter search.

        Returns:
            Dict with:
            - "best_params": dict of best hyperparameters
            - "best_value": float - best metric value
            - "best_model_path": str - path to best model
            - "all_trials": list of trial results
            - "study": optuna.Study object
        """
        import optuna

        study = optuna.create_study(
            direction=self.optuna_config.direction,
            pruner=self._get_pruner(),
        )

        study.optimize(
            lambda trial: self._objective(trial, dataset, callbacks),
            n_trials=self.optuna_config.n_trials,
            timeout=self.optuna_config.timeout,
        )

        return {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "best_model_path": study.best_trial.user_attrs.get("model_path"),
            "all_trials": [
                {"params": t.params, "value": t.value}
                for t in study.trials
            ],
        }

    def _objective(self, trial, dataset, callbacks) -> float:
        """Single Optuna trial: suggest params, train, return metric."""
        # 1. Clone config
        # 2. Apply trial.suggest_*() for each param in search_space
        # 3. Call backend.train() with modified config
        # 4. Extract and return the optimization metric
        ...

    def _apply_suggestions(self, trial, config) -> ForgeConfig:
        """Apply Optuna suggestions to config based on search_space.

        search_space format:
        {
            "training.learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": true},
            "training.batch_size": {"type": "categorical", "choices": [4, 8, 16]},
            "lora.rank": {"type": "int", "low": 4, "high": 64, "step": 4},
        }
        """
        ...

    def _get_pruner(self):
        """Get Optuna pruner based on config."""
        import optuna

        if self.optuna_config.pruner == "median":
            return optuna.pruners.MedianPruner()
        elif self.optuna_config.pruner == "hyperband":
            return optuna.pruners.HyperbandPruner()
        return optuna.pruners.NopPruner()
```

### 7.3 Integration Points

- **CLI layer**: `forge train llm/vision/audio/multimodal/ml` commands check `config.optuna.enabled`. If true, wrap training in `OptunaSearchRunner.run()` instead of direct `backend.train()`.
- **Backend layer**: No changes. Backends are unaware of Optuna.
- **Callbacks**: An `OptunaReportCallback` (implementing `TrainingCallback`) reports intermediate metrics to Optuna for pruning during HF Trainer-based training.

### 7.4 YAML Config Example

```yaml
optuna:
  enabled: true
  n_trials: 30
  direction: minimize
  metric: eval_loss
  pruner: hyperband
  search_space:
    training.learning_rate:
      type: float
      low: 1e-6
      high: 1e-3
      log: true
    training.batch_size:
      type: categorical
      choices: [2, 4, 8, 16]
    lora.rank:
      type: int
      low: 4
      high: 64
      step: 4
    training.weight_decay:
      type: float
      low: 0.0
      high: 0.1
```

---

## 8. Pipeline Runner

### 8.1 Design

The pipeline runner executes multi-step ML pipelines defined in YAML. It resolves dependencies as a DAG and runs steps in dependency order, with optional parallelism for independent steps.

### 8.2 Pipeline Config Schema - `src/forgeml/pipeline/schema.py`

```python
class PipelineStep(BaseModel):
    """A single step in a pipeline."""
    model_config = ConfigDict(extra="forbid")

    name: str
    command: str                        # e.g., "forge train llm"
    args: dict[str, Any] = {}           # Command arguments
    depends_on: list[str] = []          # Step names this depends on
    when: str | None = None             # Conditional expression
    retry: int = 0                      # Number of retries on failure
    timeout: int | None = None          # Timeout in seconds
    env: dict[str, str] | None = None   # Extra environment variables


class PipelineConfig(BaseModel):
    """Root pipeline configuration."""
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    steps: list[PipelineStep]
    env: dict[str, str] | None = None   # Global environment variables
```

### 8.3 DAG Engine - `src/forgeml/pipeline/engine.py`

```python
class PipelineEngine:
    """Execute pipelines as a DAG.

    Features:
    - Topological sort for execution order
    - Cycle detection
    - Conditional execution (when expressions)
    - Step-level retry
    - Step-level timeout
    - Status tracking (pending, running, success, failed, skipped)
    - Rich progress display
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.step_results: dict[str, StepResult] = {}

    def run(self) -> PipelineResult:
        """Execute the pipeline.

        Returns:
            PipelineResult with per-step statuses and metrics.
        """
        # 1. Build adjacency graph from depends_on
        # 2. Topological sort (detect cycles)
        # 3. Execute steps in order
        # 4. For each step:
        #    a. Check depends_on statuses (all must be "success")
        #    b. Evaluate "when" condition if present
        #    c. Build command from step.command + step.args
        #    d. Execute via subprocess (argument list, no shell=True)
        #    e. Record result (status, metrics, duration)
        # 5. Return PipelineResult
        ...

    def _topological_sort(self) -> list[PipelineStep]:
        """Kahn's algorithm for topological sort with cycle detection."""
        ...

    def _evaluate_condition(self, when_expr: str) -> bool:
        """Evaluate a when condition against step results.

        Supports: step_name.status == "success", step_name.metrics.key > value
        Uses a safe expression evaluator (no eval()).
        """
        ...

    def _execute_step(self, step: PipelineStep) -> StepResult:
        """Execute a single pipeline step."""
        # Build command args list
        # Run via safe_subprocess (no shell=True)
        # Return StepResult
        ...
```

### 8.4 CLI Command - `src/forgeml/cli/run.py`

```python
@app.command("run")
def run_pipeline(
    pipeline: str = typer.Argument(..., help="Path to pipeline.yaml"),
    dry_run: bool = typer.Option(False, help="Show execution plan without running"),
):
    """Execute a multi-step ML pipeline."""
    ...
```

### 8.5 Example Pipeline YAML

```yaml
name: "audio-asr-pipeline"
steps:
  - name: prepare-data
    command: "forge data prepare"
    args:
      config: configs/whisper-asr.yaml

  - name: train-whisper
    command: "forge train audio"
    args:
      config: configs/whisper-asr.yaml
    depends_on: [prepare-data]

  - name: evaluate
    command: "forge eval audio"
    args:
      model: ./output/final
      dataset: mozilla-foundation/common_voice_16_1
      split: test
    depends_on: [train-whisper]

  - name: publish
    command: "forge publish hf"
    args:
      model: ./output/final
      repo: my-org/whisper-arabic
    depends_on: [evaluate]
    when: "evaluate.metrics.wer < 0.15"
```

---

## 9. DVC and Cleanlab Integration

### 9.1 DVC Data Versioning - `src/forgeml/data/versioning.py`

```python
class DVCVersioning:
    """Data versioning with DVC.

    Provides snapshot and restore operations for datasets.
    DVC must be initialized in the project (dvc init).
    """

    def snapshot(self, data_path: str, message: str | None = None) -> str:
        """Create a DVC-tracked snapshot of a dataset.

        Args:
            data_path: Path to the data directory or file.
            message: Optional commit message.

        Returns:
            DVC hash identifier.
        """
        # 1. dvc add <data_path>
        # 2. git add <data_path>.dvc .gitignore
        # 3. git commit -m message
        # 4. Return hash
        ...

    def restore(self, version: str) -> None:
        """Restore a specific data version.

        Args:
            version: DVC hash or git tag.
        """
        # dvc checkout + git checkout
        ...

    def list_versions(self) -> list[dict[str, str]]:
        """List all tracked data versions."""
        ...

    def is_initialized(self) -> bool:
        """Check if DVC is initialized in the current project."""
        ...
```

CLI integration: `forge data version --snapshot ./data/training --message "v1.0 training data"`.

### 9.2 Cleanlab Data Quality - `src/forgeml/data/quality.py`

```python
class DataQualityChecker:
    """Data quality analysis using Cleanlab.

    Identifies label errors, outliers, and near-duplicates.
    """

    def check_labels(
        self,
        dataset: Any,
        label_column: str,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        """Find likely label errors in a dataset.

        Args:
            dataset: HuggingFace Dataset or DataFrame.
            label_column: Column containing labels.
            model_path: Optional model for confident learning.

        Returns:
            Dict with:
            - "issues": list of sample indices with suspected errors
            - "severity": float score per issue
            - "stats": overall quality statistics
        """
        # 1. If model_path provided, get out-of-sample predicted probabilities
        # 2. Use cleanlab.find_label_issues()
        # 3. Return ranked issue list
        ...

    def check_outliers(self, dataset: Any, features: list[str]) -> dict[str, Any]:
        """Find outlier samples."""
        ...

    def check_duplicates(self, dataset: Any, threshold: float = 0.95) -> dict[str, Any]:
        """Find near-duplicate samples."""
        ...
```

CLI integration: `forge data validate --quality --label-column label ./data/training`.

---

## 10. Dependency Management

### 10.1 New extras_require Groups in `pyproject.toml`

```toml
[project.optional-dependencies]
# ... existing groups unchanged ...

# Phase 3 groups
audio = [
    "torch>=2.0",
    "transformers>=4.40",
    "datasets>=2.19",
    "accelerate>=0.30",
    "librosa>=0.10",
    "soundfile>=0.12",
    "jiwer>=3.0",           # WER computation
]
tts = [
    "TTS>=0.22",            # Coqui TTS
]
multimodal = [
    "torch>=2.0",
    "transformers>=4.40",
    "datasets>=2.19",
    "accelerate>=0.30",
    "peft>=0.11",
    "Pillow>=10.0",
]
tabular = [
    "scikit-learn>=1.4",
    "pandas>=2.0",
    "joblib>=1.3",
]
xgboost = [
    "xgboost>=2.0",
    "pandas>=2.0",
]
lightgbm = [
    "lightgbm>=4.0",
    "pandas>=2.0",
]
catboost = [
    "catboost>=1.2",
    "pandas>=2.0",
]
timeseries = [
    "prophet>=1.1",
    "pandas>=2.0",
]
optuna = [
    "optuna>=3.5",
]
augmentation = [
    "albumentations>=1.4",   # Vision
    "audiomentations>=0.35", # Audio
    "nlpaug>=1.1",           # Text
]
dvc = [
    "dvc>=3.0",
]
cleanlab = [
    "cleanlab>=2.6",
]
pipeline = [
    # No extra deps - uses subprocess to invoke forge commands
]
vlm-eval = [
    "vlmeval>=0.1",          # VLMEvalKit
]

# Updated all group
all = [
    "forgeml[torch,trl,monitoring,audio,multimodal,tabular,optuna]",
]
```

### 10.2 Lazy Import Pattern

All new backends follow the existing lazy-import pattern. Heavy imports are inside method bodies, never at module top level:

```python
# Correct: lazy import inside method
def train(self, config, dataset, ...):
    from transformers import WhisperForConditionalGeneration  # lazy
    ...

# Wrong: top-level import
import transformers  # DO NOT DO THIS
```

---

## 11. File Structure

### 11.1 New Files

```
src/forgeml/
├── backends/
│   ├── whisper.py                    # WhisperBackend (audio/asr)
│   ├── coqui_tts.py                  # CoquiTTSBackend (audio/tts)
│   ├── audio_classification.py       # AudioClassificationBackend
│   ├── llava.py                      # LLaVABackend (multimodal/vlm)
│   ├── sklearn_backend.py            # SklearnBackend (tabular/*)
│   ├── xgboost_backend.py            # XGBoostBackend
│   ├── lightgbm_backend.py           # LightGBMBackend
│   ├── catboost_backend.py           # CatBoostBackend
│   └── prophet_backend.py            # ProphetBackend (tabular/time_series)
├── tasks/
│   ├── audio.py                      # Audio task registrations
│   ├── multimodal.py                 # Multimodal task registrations
│   └── tabular.py                    # Tabular task registrations
├── data/
│   ├── audio_loader.py               # Audio data loading + resampling
│   ├── multimodal_loader.py          # VLM data loading (image + text)
│   ├── tabular_loader.py             # Tabular data loading + feature eng
│   ├── augmentation.py               # Modality-aware augmentation pipeline
│   ├── versioning.py                 # DVC integration
│   └── quality.py                    # Cleanlab data quality
├── evaluation/
│   ├── audio.py                      # WER/CER evaluator
│   ├── vlm.py                        # VLMEvalKit evaluator
│   └── classical.py                  # Classical ML metrics evaluator
├── optuna/
│   ├── __init__.py
│   ├── runner.py                     # OptunaSearchRunner
│   └── callbacks.py                  # OptunaReportCallback
├── pipeline/
│   ├── __init__.py
│   ├── schema.py                     # PipelineConfig, PipelineStep models
│   └── engine.py                     # DAG execution engine
└── cli/
    └── run.py                        # forge run command
```

### 11.2 Modified Files

```
src/forgeml/
├── backends/
│   ├── base.py                       # + AudioBackend, MultimodalBackend, TabularBackend
│   └── registry.py                   # + _MODALITY_PRIORITY entries, + _hints
├── tasks/
│   ├── types.py                      # + TABULAR in Modality enum, + aliases
│   └── __init__.py                   # + import audio, multimodal, tabular
├── config/
│   ├── models.py                     # + AudioConfig, MultimodalConfig, TabularConfig,
│   │                                 #   AugmentationConfig, OptunaConfig on ForgeConfig
│   └── defaults.py                   # + default configs for new task types
├── cli/
│   ├── train.py                      # + train_audio, train_multimodal, train_ml commands
│   ├── eval.py                       # + eval_audio, eval_multimodal, eval_ml commands
│   └── __init__.py                   # + register run_app
├── data/
│   └── formats.py                    # + new DataFormat enum values
└── pyproject.toml                    # + new extras_require groups
```

### 11.3 New Config Templates

```
configs/templates/
├── audio-asr.yaml                    # Whisper ASR template
├── audio-tts.yaml                    # Coqui TTS template
├── audio-classification.yaml         # Audio classification template
├── multimodal-vlm.yaml              # LLaVA VLM template
├── tabular-classification.yaml       # sklearn/XGBoost classification
├── tabular-regression.yaml           # Regression template
├── tabular-timeseries.yaml           # Prophet time series template
└── pipeline-example.yaml             # Multi-step pipeline template
```

---

## 12. Integration Points

### 12.1 How New Components Connect to Existing Ones

| New Component | Connects To | Integration Method |
|---|---|---|
| AudioBackend subclasses | `BaseBackend` ABC | Inheritance; `register_backend()` self-registration |
| MultimodalBackend subclasses | `BaseBackend` ABC | Inheritance; `register_backend()` self-registration |
| TabularBackend subclasses | `BaseBackend` ABC | Inheritance; `register_backend()` self-registration |
| Audio/Multimodal/Tabular task types | Task registry | `register_task()` in task module files |
| New config models | `ForgeConfig` | Optional fields with `None` defaults |
| New data loaders | CLI `train_*` commands | Loader instantiated in CLI, data dict passed to backend.train() |
| OptunaSearchRunner | CLI + any backend | Wraps `backend.train()` if `config.optuna.enabled` |
| PipelineEngine | CLI `forge run` | Executes forge CLI commands via subprocess |
| DVCVersioning | CLI `forge data version` | Calls DVC CLI via safe subprocess |
| Cleanlab | CLI `forge data validate` | Library call within data quality module |
| Augmentation | Data loaders | Called during data loading/preprocessing |
| New evaluators | CLI `forge eval *` | Follow `BaseEvaluator` ABC pattern |

### 12.2 Data Flow

```
YAML Config
    |
    v
ConfigLoader (load_config) -> ForgeConfig (Pydantic validated)
    |
    v
CLI Command (train_audio / train_multimodal / train_ml)
    |
    v
DataLoader (audio_loader / multimodal_loader / tabular_loader)
    |                           |
    v                           v (optional)
AugmentationPipeline      DVCVersioning (snapshot before training)
    |
    v (optional)
OptunaSearchRunner (if optuna.enabled)
    |
    v
Backend.train(config, dataset) -> TrainResult
    |
    v
Evaluator (WER / VLMEval / ClassicalML metrics)
    |
    v
Output (model artifacts, metrics, logs)
```

### 12.3 Backend Self-Registration Pattern

Each new backend file follows the established pattern:

```python
# At bottom of each backend module:
register_backend("whisper", WhisperBackend)
```

The `_discover_backends()` function in `registry.py` auto-imports all modules in the `backends/` package via `pkgutil.iter_modules()`, triggering registration. No manual import list needed. The `skip_modules` set in `_discover_backends()` does not need updating since new backend files are not infrastructure modules.

### 12.4 Task Auto-Discovery

Task modules need to be imported to register. In `src/forgeml/tasks/__init__.py`, add:

```python
from forgeml.tasks import audio, multimodal, tabular  # noqa: F401
```

This follows the existing pattern where `text.py` and `vision.py` are imported in `__init__.py`.

---

## 13. Suggested Tests

### 13.1 Unit Tests

```
tests/
├── test_backends/
│   ├── test_whisper.py               # WhisperBackend unit tests
│   │   - test_name_and_supported_tasks
│   │   - test_check_requirements (mock importlib)
│   │   - test_train_config_mapping (verify Seq2SeqTrainingArguments)
│   │   - test_transcribe_pipeline
│   ├── test_coqui_tts.py
│   │   - test_name_and_supported_tasks
│   │   - test_check_requirements
│   │   - test_synthesize
│   ├── test_audio_classification.py
│   ├── test_llava.py
│   │   - test_name_and_supported_tasks
│   │   - test_infer_input_validation
│   │   - test_export_gguf_vision (mock llama.cpp)
│   ├── test_sklearn_backend.py
│   │   - test_classification_train (iris dataset)
│   │   - test_regression_train (boston-like dataset)
│   │   - test_clustering_train
│   │   - test_anomaly_detection_train
│   │   - test_predict
│   │   - test_feature_importance
│   │   - test_onnx_export
│   ├── test_xgboost_backend.py
│   ├── test_lightgbm_backend.py
│   ├── test_catboost_backend.py
│   └── test_prophet_backend.py
│       - test_time_series_train (synthetic data)
│       - test_forecast
│       - test_cross_validation
├── test_tasks/
│   ├── test_audio_tasks.py           # Audio task registration
│   ├── test_multimodal_tasks.py
│   └── test_tabular_tasks.py
│       - test_all_tasks_registered
│       - test_task_type_parsing ("tabular/classification")
│       - test_modality_aliases ("ml/classification" -> error with hint)
├── test_config/
│   ├── test_audio_config.py          # AudioConfig validation
│   ├── test_multimodal_config.py
│   ├── test_tabular_config.py
│   ├── test_optuna_config.py
│   └── test_backward_compat.py       # Existing configs still parse
├── test_data/
│   ├── test_audio_loader.py
│   │   - test_load_local_wav
│   │   - test_resample
│   │   - test_duration_filter
│   ├── test_tabular_loader.py
│   │   - test_load_csv
│   │   - test_load_parquet
│   │   - test_auto_detect_types
│   │   - test_temporal_split
│   │   - test_time_series_features
│   ├── test_multimodal_loader.py
│   ├── test_augmentation.py
│   │   - test_vision_augmentation (Albumentations)
│   │   - test_audio_augmentation (audiomentations)
│   │   - test_text_augmentation (nlpaug)
│   ├── test_versioning.py            # DVC integration (mocked)
│   └── test_quality.py               # Cleanlab integration (mocked)
├── test_evaluation/
│   ├── test_audio_evaluator.py       # WER computation
│   ├── test_vlm_evaluator.py
│   └── test_classical_evaluator.py
│       - test_classification_metrics
│       - test_regression_metrics
│       - test_clustering_metrics
├── test_optuna/
│   ├── test_runner.py
│   │   - test_search_space_parsing
│   │   - test_objective_wrapping
│   │   - test_pruner_selection
│   └── test_callbacks.py
└── test_pipeline/
    ├── test_schema.py                # Pipeline config validation
    └── test_engine.py
        - test_topological_sort
        - test_cycle_detection
        - test_condition_evaluation
        - test_step_execution (mocked subprocess)
        - test_dependency_failure_propagation
```

### 13.2 Integration Tests

```
tests/integration/
├── test_sklearn_e2e.py               # Full sklearn train + eval on iris dataset
├── test_xgboost_e2e.py               # XGBoost train + predict on synthetic data
├── test_audio_loader_hf.py           # Load a small HF audio dataset (mocked)
├── test_tabular_loader_csv.py        # Load + preprocess a local CSV
├── test_pipeline_e2e.py              # Simple 2-step pipeline execution
└── test_optuna_sklearn.py            # Optuna + sklearn (fast, CPU-only)
```

### 13.3 Test Fixtures

```
tests/fixtures/
├── audio/
│   ├── sample.wav                    # Short 1-second audio file
│   └── metadata.json                 # Audio metadata for testing
├── tabular/
│   ├── iris.csv                      # Small classification dataset
│   ├── regression.csv                # Small regression dataset
│   └── timeseries.csv                # Small time series dataset
├── multimodal/
│   ├── sample_image.jpg              # Test image for VLM
│   └── conversations.json            # LLaVA-format conversations
├── configs/
│   ├── audio-asr-test.yaml
│   ├── tabular-classification-test.yaml
│   ├── tabular-timeseries-test.yaml
│   ├── multimodal-vlm-test.yaml
│   ├── optuna-test.yaml
│   └── pipeline-test.yaml
```

---

## 14. Implementation Priority and Phasing

### Phase 3a: Tabular/Classical ML (lowest risk, fastest value)
1. `TabularBackend` ABC in `base.py`
2. `SklearnBackend` implementation
3. `XGBoostBackend`, `LightGBMBackend`, `CatBoostBackend`
4. `TabularLoader`
5. `ClassicalMLEvaluator`
6. Tabular task registrations and config defaults
7. `forge train ml` CLI command
8. `ProphetBackend` for time series

### Phase 3b: Audio
1. `AudioBackend` ABC in `base.py`
2. `WhisperBackend` implementation
3. `AudioLoader` with resampling
4. `AudioEvaluator` (WER)
5. Audio task registrations and config
6. `forge train audio` CLI command
7. `CoquiTTSBackend`
8. `AudioClassificationBackend`
9. Audio augmentation (audiomentations)

### Phase 3c: Multimodal
1. `MultimodalBackend` ABC in `base.py`
2. `LLaVABackend` implementation
3. `MultimodalLoader` (LLaVA format)
4. GGUF vision export extension
5. `VLMEvaluator`
6. `forge train multimodal` CLI command

### Phase 3d: Cross-cutting Infrastructure
1. Optuna integration (`OptunaSearchRunner`)
2. Data augmentation pipeline (`AugmentationPipeline`)
3. Pipeline runner (`PipelineEngine` + `forge run`)
4. DVC versioning
5. Cleanlab data quality

This ordering minimizes risk: tabular backends are self-contained (no GPU needed for testing), audio uses well-established HF Trainer patterns, multimodal is most complex, and cross-cutting features layer on top of working backends.
