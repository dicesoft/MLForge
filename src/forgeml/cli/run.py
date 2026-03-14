"""forge run — pipeline runner CLI command."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from forgeml.cli.console import console, error, info, success
from forgeml.exceptions import PipelineError

run_app = typer.Typer(
    name="run",
    help="Run multi-step ML pipelines.",
    no_args_is_help=True,
)


@run_app.command("pipeline")
def run_pipeline_cmd(
    config: str = typer.Argument(
        ...,
        help="Path to pipeline YAML config file.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show execution plan without running steps.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume from last checkpoint, skipping completed steps.",
    ),
    step: str | None = typer.Option(  # noqa: UP007
        None,
        "--step",
        "-s",
        help="Run a single step by name.",
    ),
    output_dir: str = typer.Option(
        "./pipeline_output",
        "--output-dir",
        "-o",
        help="Output directory for pipeline state.",
    ),
) -> None:
    """Execute a multi-step ML pipeline from a YAML config.

    The pipeline config defines steps with commands, dependencies,
    and optional conditions.  Steps are executed in dependency order.
    """
    from rich.table import Table

    config_path = Path(config)
    if not config_path.exists():
        error(f"Pipeline config not found: {config_path}")
        raise typer.Exit(code=2)

    # Load pipeline config
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            error("Pipeline config must be a YAML mapping.")
            raise typer.Exit(code=2)

        from forgeml.config.pipeline import PipelineConfig

        pipeline_config = PipelineConfig(**raw)
    except PipelineError as exc:
        error(str(exc))
        raise typer.Exit(code=13) from None
    except Exception as exc:
        error(f"Failed to load pipeline config: {exc}")
        raise typer.Exit(code=2) from None

    info(f"Pipeline: {pipeline_config.name}")
    info(f"Steps: {len(pipeline_config.steps)}")

    if dry_run:
        # Show execution plan
        try:
            from forgeml.pipeline.engine import get_execution_plan

            plan = get_execution_plan(pipeline_config)

            table = Table(title="Execution Plan")
            table.add_column("#", style="cyan", width=4)
            table.add_column("Step", style="green")
            table.add_column("Command", style="yellow")
            table.add_column("Depends On", style="blue")
            table.add_column("Condition", style="magenta")

            for entry in plan:
                deps = ", ".join(entry.get("depends_on", []))  # type: ignore[arg-type]
                cond = entry.get("when", "")
                args = " ".join(entry.get("args", []))  # type: ignore[arg-type]
                cmd = f"{entry['command']}"
                if args:
                    cmd += f" {args}"
                table.add_row(
                    str(entry["order"]),
                    str(entry["name"]),
                    cmd,
                    deps or "-",
                    str(cond) if cond else "-",
                )

            console.print(table)
            success("Dry run complete. No steps were executed.")

        except PipelineError as exc:
            error(str(exc))
            raise typer.Exit(code=13) from None

        return

    # Execute pipeline
    try:
        from forgeml.pipeline.executor import run_pipeline

        if resume:
            info("Resuming pipeline from last checkpoint...")
        if step:
            info(f"Running single step: {step}")

        console.print()
        state = run_pipeline(
            config=pipeline_config,
            output_dir=output_dir,
            resume=resume,
            dry_run=False,
            single_step=step,
        )

        # Show results
        console.print()
        all_steps = state.get_all_steps()

        table = Table(title="Pipeline Results")
        table.add_column("Step", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Exit Code", style="yellow")

        for step_name, step_info in all_steps.items():
            status = step_info["status"]
            exit_code = step_info.get("exit_code", "-")
            style = "green" if status == "completed" else "red" if status == "failed" else "yellow"
            table.add_row(step_name, f"[{style}]{status}[/{style}]", str(exit_code or "-"))

        console.print(table)

        # Check for failures
        failed = [n for n, i in all_steps.items() if i["status"] == "failed"]
        if failed:
            error(f"Pipeline failed at step(s): {', '.join(failed)}")
            raise typer.Exit(code=1)

        success("Pipeline completed successfully.")

    except PipelineError as exc:
        error(str(exc))
        raise typer.Exit(code=13) from None
    except Exception as exc:
        error(f"Pipeline execution failed: {exc}")
        raise typer.Exit(code=1) from None
