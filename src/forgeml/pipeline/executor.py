"""Pipeline step executor.

Runs individual pipeline steps as subprocesses (using ``forge`` commands)
with environment variable support, timeouts, and ``when`` condition
evaluation.  Never uses ``shell=True``.
"""

from __future__ import annotations

import logging
import shlex
import shutil
import subprocess

from forgeml.config.pipeline import PipelineConfig, PipelineStep
from forgeml.exceptions import PipelineError
from forgeml.pipeline.engine import topological_sort
from forgeml.pipeline.expressions import ExpressionError, evaluate
from forgeml.pipeline.state import PipelineState

logger = logging.getLogger(__name__)


def _find_forge_executable() -> str:
    """Find the ``forge`` CLI executable."""
    forge_path = shutil.which("forge")
    if forge_path is None:
        forge_path = shutil.which("forgeml")
    if forge_path is None:
        raise PipelineError("Cannot find 'forge' or 'forgeml' on PATH.")
    return forge_path


def _build_command(step: PipelineStep, variables: dict[str, str]) -> list[str]:
    """Build the subprocess command list for a step.

    The command is split on whitespace and args are appended.
    Variable substitution is applied using ``${var}`` syntax.

    When ``step.shell`` is False (default), the ``forge`` executable is
    prepended.  When True, the command is parsed with :func:`shlex.split`
    and used directly (no ``forge`` prefix).  ``shell=True`` is **never**
    passed to :func:`subprocess.run`.
    """

    # Apply variable substitution
    def _substitute(s: str) -> str:
        for key, value in variables.items():
            s = s.replace(f"${{{key}}}", value)
        return s

    substituted_command = _substitute(step.command.strip())

    if step.shell:
        # Shell command: parse with shlex for safety, no forge prefix
        cmd = shlex.split(substituted_command)
    else:
        # Forge command (default): prepend forge executable
        forge = _find_forge_executable()
        cmd_parts = substituted_command.split()
        cmd = [forge] + cmd_parts

    # Append step args
    for arg in step.args:
        cmd.append(_substitute(arg))

    return cmd


def _evaluate_when_condition(
    step: PipelineStep,
    state: PipelineState,
) -> bool:
    """Evaluate a step's ``when`` condition.

    Returns True if the step should run (condition is met or no condition).
    """
    if step.when is None:
        return True

    context = state.get_context()

    try:
        return evaluate(step.when, context)
    except ExpressionError as exc:
        raise PipelineError(f"Invalid 'when' condition for step '{step.name}': {exc}") from exc


def execute_step(
    step: PipelineStep,
    state: PipelineState,
    variables: dict[str, str],
    dry_run: bool = False,
) -> bool:
    """Execute a single pipeline step.

    Args:
        step: Step to execute.
        state: Pipeline state tracker.
        variables: Pipeline-level variables for substitution.
        dry_run: If True, log the command but don't run it.

    Returns:
        True if the step succeeded, False otherwise.

    Raises:
        PipelineError: If command construction or execution fails fatally.
    """
    # Check when condition
    if not _evaluate_when_condition(step, state):
        logger.info("Step '%s' skipped (when condition not met).", step.name)
        state.set_skipped(step.name, reason="when condition not met")
        return True

    cmd = _build_command(step, variables)
    cmd_str = " ".join(cmd)

    if dry_run:
        logger.info("[DRY RUN] Step '%s': %s", step.name, cmd_str)
        return True

    # Merge environment variables
    import os

    env = dict(os.environ)
    env.update(step.env)

    state.set_running(step.name)
    logger.info("Running step '%s': %s", step.name, cmd_str)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=step.timeout,
        )

        if result.returncode == 0:
            state.set_completed(step.name, exit_code=0)
            logger.info("Step '%s' completed successfully.", step.name)
            return True
        else:
            stderr = result.stderr.strip()
            state.set_failed(step.name, exit_code=result.returncode, error=stderr)
            logger.error(
                "Step '%s' failed (exit %d): %s",
                step.name,
                result.returncode,
                stderr[:500],
            )
            return False

    except subprocess.TimeoutExpired:
        state.set_failed(
            step.name,
            exit_code=-1,
            error=f"Timeout after {step.timeout}s",
        )
        logger.error("Step '%s' timed out after %ds.", step.name, step.timeout)
        return False
    except FileNotFoundError as exc:
        state.set_failed(step.name, exit_code=-1, error=str(exc))
        raise PipelineError(f"Failed to execute step '{step.name}': {exc}") from exc


def run_pipeline(
    config: PipelineConfig,
    output_dir: str,
    resume: bool = False,
    dry_run: bool = False,
    single_step: str | None = None,
) -> PipelineState:
    """Execute a full pipeline in dependency order.

    Args:
        config: Pipeline configuration.
        output_dir: Directory for state persistence.
        resume: If True, skip previously completed steps.
        dry_run: If True, show commands without executing.
        single_step: If set, only run this specific step.

    Returns:
        Final pipeline state.

    Raises:
        PipelineError: If a step fails or configuration is invalid.
    """
    ordered_steps = topological_sort(config)
    state = PipelineState(config.name, output_dir)

    if resume:
        loaded = state.load()
        if loaded:
            logger.info("Resuming pipeline from saved state.")
        else:
            logger.info("No previous state found, starting fresh.")

    # Initialise all steps
    for step in ordered_steps:
        state.init_step(step.name)

    if single_step:
        # Find the specific step
        target = None
        for step in ordered_steps:
            if step.name == single_step:
                target = step
                break
        if target is None:
            raise PipelineError(
                f"Step '{single_step}' not found. "
                f"Available: {', '.join(s.name for s in ordered_steps)}"
            )
        execute_step(target, state, config.variables, dry_run=dry_run)
        return state

    # Execute all steps in order
    for step in ordered_steps:
        if resume and state.is_completed(step.name):
            logger.info("Skipping completed step '%s'.", step.name)
            continue

        ok = execute_step(step, state, config.variables, dry_run=dry_run)
        if not ok and not dry_run:
            logger.error("Pipeline stopped at failed step '%s'.", step.name)
            break

    return state
