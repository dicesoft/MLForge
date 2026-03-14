"""Pipeline state tracking for resume and re-run support.

Persists step execution state to a JSON file so that pipelines can be
resumed after interruption (skipping already-completed steps).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StepStatus(str, Enum):
    """Possible states for a pipeline step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PipelineState:
    """Tracks execution state for a pipeline run."""

    def __init__(self, pipeline_name: str, output_dir: str | Path) -> None:
        self.pipeline_name = pipeline_name
        self.output_dir = Path(output_dir)
        self.state_file = self.output_dir / ".pipeline_state.json"
        self._steps: dict[str, dict[str, Any]] = {}
        self._started_at: str | None = None

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def load(self) -> bool:
        """Load state from disk.

        Returns:
            True if state was loaded, False if no state file exists.
        """
        if not self.state_file.exists():
            return False

        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self._steps = data.get("steps", {})
            self._started_at = data.get("started_at")
            return True
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load pipeline state: %s", exc)
            return False

    def save(self) -> None:
        """Persist current state to disk."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "pipeline_name": self.pipeline_name,
            "started_at": self._started_at,
            "updated_at": self._now(),
            "steps": self._steps,
        }
        self.state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def reset(self) -> None:
        """Reset all step states to pending (for re-run)."""
        for step_name in self._steps:
            self._steps[step_name] = {
                "status": StepStatus.PENDING.value,
                "started_at": None,
                "completed_at": None,
                "exit_code": None,
                "error": None,
            }
        self._started_at = self._now()
        self.save()

    def init_step(self, step_name: str) -> None:
        """Register a step if not already tracked."""
        if step_name not in self._steps:
            self._steps[step_name] = {
                "status": StepStatus.PENDING.value,
                "started_at": None,
                "completed_at": None,
                "exit_code": None,
                "error": None,
            }

    def set_running(self, step_name: str) -> None:
        """Mark a step as currently running."""
        self.init_step(step_name)
        if self._started_at is None:
            self._started_at = self._now()
        self._steps[step_name]["status"] = StepStatus.RUNNING.value
        self._steps[step_name]["started_at"] = self._now()
        self.save()

    def set_completed(self, step_name: str, exit_code: int = 0) -> None:
        """Mark a step as completed."""
        self.init_step(step_name)
        self._steps[step_name]["status"] = StepStatus.COMPLETED.value
        self._steps[step_name]["completed_at"] = self._now()
        self._steps[step_name]["exit_code"] = exit_code
        self.save()

    def set_failed(self, step_name: str, exit_code: int = 1, error: str = "") -> None:
        """Mark a step as failed."""
        self.init_step(step_name)
        self._steps[step_name]["status"] = StepStatus.FAILED.value
        self._steps[step_name]["completed_at"] = self._now()
        self._steps[step_name]["exit_code"] = exit_code
        self._steps[step_name]["error"] = error
        self.save()

    def set_skipped(self, step_name: str, reason: str = "") -> None:
        """Mark a step as skipped."""
        self.init_step(step_name)
        self._steps[step_name]["status"] = StepStatus.SKIPPED.value
        self._steps[step_name]["completed_at"] = self._now()
        self._steps[step_name]["error"] = reason
        self.save()

    def get_status(self, step_name: str) -> StepStatus:
        """Get current status of a step."""
        info = self._steps.get(step_name)
        if info is None:
            return StepStatus.PENDING
        return StepStatus(info["status"])

    def is_completed(self, step_name: str) -> bool:
        """Check if a step has completed successfully."""
        return self.get_status(step_name) == StepStatus.COMPLETED

    def get_step_info(self, step_name: str) -> dict[str, Any]:
        """Get full state info for a step."""
        return self._steps.get(
            step_name,
            {
                "status": StepStatus.PENDING.value,
                "started_at": None,
                "completed_at": None,
                "exit_code": None,
                "error": None,
            },
        )

    def get_all_steps(self) -> dict[str, dict[str, Any]]:
        """Return a copy of all step states."""
        return dict(self._steps)

    def get_context(self) -> dict[str, Any]:
        """Build a context dict for expression evaluation.

        Returns a dict like ``{"steps": {"train": {"exit_code": 0, ...}}}``.
        """
        ctx: dict[str, Any] = {"steps": {}}
        for name, info in self._steps.items():
            ctx["steps"][name] = {
                "status": info["status"],
                "exit_code": info.get("exit_code"),
            }
        return ctx
