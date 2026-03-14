"""Training result dataclass."""

from __future__ import annotations

import json as json_lib
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TrainResult:
    """Result of a training run."""

    model_path: str
    metrics: dict[str, float] = field(default_factory=dict)
    run_id: str = ""
    artifacts: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    checkpoint_path: str | None = None
    baseline_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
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
        """Write train_result.json to output directory.

        Uses atomic write via temp file + os.replace() to avoid
        partial writes on crash.
        """
        target_dir = Path(output_dir or self.model_path)
        if target_dir.is_file():
            target_dir = target_dir.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        result_path = target_dir / "train_result.json"

        content = json_lib.dumps(self.to_dict(), indent=2, default=str) + "\n"

        # Atomic write: write to temp file then replace
        fd, tmp_path = tempfile.mkstemp(dir=str(target_dir), suffix=".tmp", prefix="train_result_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, str(result_path))
        except BaseException:
            # Clean up temp file on any failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        return str(result_path)
