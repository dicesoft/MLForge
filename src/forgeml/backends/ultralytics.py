"""Ultralytics YOLO backend — object detection training with AGPL-3.0 license notice."""

from __future__ import annotations

import importlib.util
import logging
import os
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import VisionBackend
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)

_AGPL_WARNING = (
    "[bold red]AGPL-3.0 License Notice[/bold red]\n\n"
    "The Ultralytics YOLO library is licensed under [bold]AGPL-3.0[/bold].\n"
    "This license has strong copyleft requirements. If you distribute\n"
    "software that uses Ultralytics, you must release your source code\n"
    "under AGPL-3.0 or obtain a commercial license from Ultralytics.\n\n"
    "ForgeML itself is MIT-licensed and is not affected, but your\n"
    "trained models and any code using the ultralytics package may be.\n\n"
    "More info: https://ultralytics.com/license"
)


def _show_agpl_warning() -> None:
    """Display the AGPL-3.0 license warning as a Rich panel."""
    from rich.panel import Panel

    from forgeml.cli.console import console

    console.print()
    console.print(
        Panel(
            _AGPL_WARNING,
            title="License Warning",
            border_style="red",
            expand=False,
        )
    )
    console.print()


def _get_device() -> str:
    """Detect the best available device."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UltralyticsBackend(VisionBackend):
    """Ultralytics YOLO backend for object detection training.

    Uses ForgeProgressDisplay since Ultralytics has its own training loop
    (not HF Trainer). Suppresses YOLO's built-in progress output and
    redirects to ForgeProgressDisplay.

    CRITICAL: Shows AGPL-3.0 license warning when this backend is selected.
    """

    extra_name = "ultralytics"
    priority = 10

    @property
    def name(self) -> str:
        return "ultralytics"

    @property
    def supported_tasks(self) -> list[str]:
        return ["vision/object_detection"]

    def check_requirements(self) -> bool:
        """Check that ultralytics is available."""
        return importlib.util.find_spec("ultralytics") is not None

    def train(
        self,
        config: ForgeConfig,
        dataset: Any,
        callbacks: list[TrainingCallback] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
        baseline: bool = False,
    ) -> TrainResult:
        """Run YOLO object detection training.

        Args:
            config: Full ForgeML configuration.
            dataset: Vision dataset dict from VisionLoader (images, annotations, classes).
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

        Returns:
            TrainResult with model path and metrics.

        Raises:
            BackendError: On training failure or missing dependencies.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        # CRITICAL: Show AGPL-3.0 license warning
        _show_agpl_warning()

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[ultralytics]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            # Load YOLO model
            from forgeml.cli.console import console as cli_console

            with cli_console.status("[bold cyan]Loading YOLO model..."):
                model = YOLO(config.model.name)

            # Use Ultralytics built-in dataset if specified
            if dataset.get("ultralytics_data"):
                data_yaml = dataset["ultralytics_data"]
            else:
                data_yaml = self._prepare_data_yaml(dataset, output_dir)

            # Map ForgeML config to YOLO training arguments
            yolo_args = self._build_yolo_args(config, output_dir, data_yaml, device)

            # Suppress YOLO's built-in verbose output
            old_verbose = os.environ.get("YOLO_VERBOSE", None)
            os.environ["YOLO_VERBOSE"] = "false"

            # Extract hardware monitor from forge callbacks if present
            _hw_monitor = None
            if callbacks:
                from forgeml.monitoring.hardware import HardwareMonitorCallback

                _hw_monitor = next(
                    (cb for cb in callbacks if isinstance(cb, HardwareMonitorCallback)), None
                )

            from forgeml.backends.progress import ForgeProgressDisplay

            total_steps = config.training.epochs
            progress = ForgeProgressDisplay(
                total_epochs=config.training.epochs,
                total_steps=total_steps,
                quiet=quiet,
                run_id=run_id,
                hw_monitor=_hw_monitor,
            )

            try:
                progress.start()

                # Run YOLO training
                results = model.train(**yolo_args)

                progress.stop()
            except Exception:
                progress.stop()
                raise
            finally:
                # Restore YOLO_VERBOSE
                if old_verbose is None:
                    os.environ.pop("YOLO_VERBOSE", None)
                else:
                    os.environ["YOLO_VERBOSE"] = old_verbose

            # Determine model save path
            model_save_path = str(output_dir / "final")
            Path(model_save_path).mkdir(parents=True, exist_ok=True)

            # Copy best model weights
            best_pt = output_dir / "weights" / "best.pt"
            last_pt = output_dir / "weights" / "last.pt"
            saved_pt = None

            if best_pt.exists():
                import shutil

                saved_pt = str(Path(model_save_path) / "best.pt")
                shutil.copy2(str(best_pt), saved_pt)
            elif last_pt.exists():
                import shutil

                saved_pt = str(Path(model_save_path) / "last.pt")
                shutil.copy2(str(last_pt), saved_pt)

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time

            # Extract metrics from YOLO results
            metrics: dict[str, float] = {"train_epochs": float(config.training.epochs)}
            if results and hasattr(results, "results_dict"):
                for key, value in results.results_dict.items():
                    if isinstance(value, (int, float)):
                        metrics[key] = float(value)

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=saved_pt or model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during YOLO training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Use a smaller YOLO model (e.g., yolov8n instead of yolov8x)\n"
                    "  3. Reduce image resolution (imgsz)"
                ) from exc
            raise BackendError(f"YOLO training failed: {exc}") from exc

    def _prepare_data_yaml(self, dataset: dict[str, Any], output_dir: Path) -> str:
        """Create a data.yaml file for YOLO training from the loaded dataset.

        Args:
            dataset: Vision dataset dict from VisionLoader.
            output_dir: Output directory to save the data.yaml.

        Returns:
            Path to the generated data.yaml file.
        """
        import yaml

        classes = dataset.get("classes", [])
        images = dataset.get("images", [])

        # Determine image root directory
        if images:
            image_root = str(Path(images[0]).parent)
        else:
            image_root = "."

        # Check if there's an existing data.yaml in the dataset
        data_config = {
            "path": image_root,
            "train": ".",
            "val": ".",
            "names": {idx: name for idx, name in enumerate(classes)},
            "nc": len(classes),
        }

        data_yaml_path = output_dir / "data.yaml"
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data_config, f, default_flow_style=False)

        return str(data_yaml_path)

    def _build_yolo_args(
        self,
        config: ForgeConfig,
        output_dir: Path,
        data_yaml: str,
        device: str,
    ) -> dict[str, Any]:
        """Map ForgeML config to Ultralytics YOLO training arguments.

        Args:
            config: ForgeML configuration.
            output_dir: Output directory for training artifacts.
            data_yaml: Path to the YOLO data.yaml file.
            device: Training device string.

        Returns:
            Dict of YOLO training keyword arguments.
        """
        args: dict[str, Any] = {
            "data": data_yaml,
            "epochs": config.training.epochs,
            "batch": config.training.batch_size,
            "lr0": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
            "warmup_epochs": max(1, config.training.warmup_steps // 10),
            "seed": config.training.seed,
            "project": str(output_dir.parent),
            "name": output_dir.name,
            "exist_ok": True,
            "device": device if device != "cpu" else "cpu",
            "verbose": False,
        }

        # FP16/BF16
        if config.training.fp16 and device == "cuda":
            args["half"] = True
        if config.training.bf16 and device == "cuda":
            args["amp"] = True

        return args

    def export_onnx(self, model_path: str, output_path: str) -> str:
        """Export YOLO model to ONNX format using built-in Ultralytics export.

        Args:
            model_path: Path to the trained YOLO .pt file.
            output_path: Path to save the ONNX model.

        Returns:
            Path to the exported ONNX file.
        """
        try:
            from ultralytics import YOLO

            # Find the .pt file
            pt_path = Path(model_path)
            if pt_path.is_dir():
                # Look for best.pt or last.pt
                candidates = list(pt_path.glob("*.pt"))
                if not candidates:
                    raise BackendError(f"No .pt files found in {model_path}")
                pt_path = candidates[0]

            model = YOLO(str(pt_path))
            export_path = model.export(format="onnx")

            # Move to output_path if different
            output_file = Path(output_path)
            if output_file.is_dir():
                output_file = output_file / "model.onnx"

            if str(export_path) != str(output_file):
                output_file.parent.mkdir(parents=True, exist_ok=True)
                import shutil

                shutil.move(str(export_path), str(output_file))

            return str(output_file)
        except ImportError as exc:
            raise BackendError(
                f"Ultralytics not available: {exc}. "
                "Install with: pip install 'forgeml[ultralytics]'"
            ) from exc
        except Exception as exc:
            raise BackendError(f"ONNX export failed: {exc}") from exc

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for YOLO training."""
        # YOLO models vary significantly in size
        base_vram_gb = 6.0
        batch_factor = config.training.batch_size / 16
        estimated_vram_mb = int(base_vram_gb * 1024 * max(1.0, batch_factor))
        return {
            "vram_mb": estimated_vram_mb,
            "disk_mb": 4096,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("ultralytics", UltralyticsBackend)
