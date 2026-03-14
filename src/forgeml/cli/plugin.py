"""CLI commands for managing ForgeML plugins."""

from __future__ import annotations

import sys
from pathlib import Path

import typer

plugin_app = typer.Typer(
    name="plugin",
    help="Manage ForgeML plugins (backends, exporters).",
    no_args_is_help=True,
)


@plugin_app.command("list")
def list_plugins() -> None:
    """List installed and activated ForgeML plugins."""
    from rich.table import Table

    from forgeml.cli import callbacks
    from forgeml.cli.console import console, info, json_output
    from forgeml.plugins import discover_plugins

    plugins = discover_plugins()

    if not plugins:
        if callbacks.json_mode:
            json_output({"plugins": []})
            return
        info("No ForgeML plugins found. Install one with: pip install forgeml-plugin-<name>")
        return

    # JSON output for agent consumption
    if callbacks.json_mode:
        json_output(
            {
                "plugins": [
                    {
                        "name": p.name,
                        "package": p.package,
                        "version": p.version,
                        "group": p.group,
                        "activated": p.activated,
                    }
                    for p in plugins
                ]
            }
        )
        return

    table = Table(title="ForgeML Plugins")
    table.add_column("Name", style="bold")
    table.add_column("Package")
    table.add_column("Version")
    table.add_column("Group")
    table.add_column("Activated", justify="center")

    for p in plugins:
        activated = "[green]Yes[/green]" if p.activated else "[dim]No[/dim]"
        table.add_row(p.name, p.package, p.version, p.group, activated)

    console.print(table)


@plugin_app.command("info")
def plugin_info(
    name: str = typer.Argument(..., help="Plugin name to inspect."),
) -> None:
    """Show detailed information about a plugin."""
    from forgeml.cli.console import console, error, info
    from forgeml.plugins import discover_plugins, validate_plugin_class

    plugins = discover_plugins()
    matches = [p for p in plugins if p.name == name]

    if not matches:
        error(f"Plugin '{name}' not found. Run 'forge plugin list' to see available plugins.")
        raise typer.Exit(1)

    plugin = matches[0]
    console.print(f"\n[bold]Plugin:[/bold] {plugin.name}")
    console.print(f"[bold]Package:[/bold] {plugin.package}")
    console.print(f"[bold]Version:[/bold] {plugin.version}")
    console.print(f"[bold]Entry Point:[/bold] {plugin.entry_point}")
    console.print(f"[bold]Group:[/bold] {plugin.group}")
    activated_str = "[green]Yes[/green]" if plugin.activated else "[yellow]No[/yellow]"
    console.print(f"[bold]Activated:[/bold] {activated_str}")

    # Try loading and validating the class
    try:
        import importlib.metadata

        eps = importlib.metadata.entry_points(group=plugin.group)
        ep = next((e for e in eps if e.name == name), None)
        if ep:
            cls = ep.load()
            errors = validate_plugin_class(cls)
            if errors:
                console.print("[bold]Validation:[/bold] [red]Failed[/red]")
                for err in errors:
                    console.print(f"  - {err}")
            else:
                console.print("[bold]Validation:[/bold] [green]Passed[/green]")
                instance = cls()
                console.print(f"[bold]Backend Name:[/bold] {instance.name}")
                tasks_str = ", ".join(instance.supported_tasks)
                console.print(f"[bold]Supported Tasks:[/bold] {tasks_str}")
    except Exception as exc:
        console.print(f"[bold]Validation:[/bold] [red]Error: {exc}[/red]")

    if not plugin.activated:
        info(f"Activate with: forge plugin activate {name}")


@plugin_app.command("activate")
def activate(
    name: str = typer.Argument(..., help="Plugin name to activate."),
) -> None:
    """Activate a plugin so it is loaded on startup."""
    from forgeml.cli.console import error, success
    from forgeml.exceptions import PluginError
    from forgeml.plugins import activate_plugin

    try:
        activate_plugin(name)
        success(f"Plugin '{name}' activated. It will be loaded on next startup.")
    except PluginError as exc:
        error(str(exc))
        raise typer.Exit(1)


@plugin_app.command("deactivate")
def deactivate(
    name: str = typer.Argument(..., help="Plugin name to deactivate."),
) -> None:
    """Deactivate a plugin so it is no longer loaded on startup."""
    from forgeml.cli.console import error, success
    from forgeml.exceptions import PluginError
    from forgeml.plugins import deactivate_plugin

    try:
        deactivate_plugin(name)
        success(f"Plugin '{name}' deactivated.")
    except PluginError as exc:
        error(str(exc))
        raise typer.Exit(1)


@plugin_app.command("install")
def install_plugin(
    name: str = typer.Argument(..., help="Plugin name to install (e.g., 'my-backend')."),
) -> None:
    """Install a ForgeML plugin package from PyPI."""
    import subprocess

    from forgeml.cli.console import error, info, success

    package_name = f"forgeml-plugin-{name}"
    info(f"Installing {package_name}...")

    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", package_name],
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        success(f"Installed {package_name}.")
        info(f"Activate the plugin with: forge plugin activate {name}")
    else:
        error(f"Failed to install {package_name}: {result.stderr.strip()}")
        raise typer.Exit(1)


@plugin_app.command("uninstall")
def uninstall_plugin(
    name: str = typer.Argument(..., help="Plugin name to uninstall."),
) -> None:
    """Uninstall a ForgeML plugin package."""
    import subprocess

    from forgeml.cli.console import error, info, success
    from forgeml.plugins import PluginState

    package_name = f"forgeml-plugin-{name}"

    # Deactivate first if active
    state = PluginState.load()
    if name in state.activated:
        state.activated.remove(name)
        state.save()
        info(f"Deactivated plugin '{name}'.")

    info(f"Uninstalling {package_name}...")

    result = subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", package_name],
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        success(f"Uninstalled {package_name}.")
    else:
        error(f"Failed to uninstall {package_name}: {result.stderr.strip()}")
        raise typer.Exit(1)


@plugin_app.command("init")
def init_plugin(
    name: str = typer.Argument(..., help="Name for the new plugin (e.g., 'my-backend')."),
    output_dir: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory (default: current directory).",
    ),
) -> None:
    """Generate a new ForgeML plugin project scaffold."""
    from forgeml.cli.console import error, success
    from forgeml.exceptions import PluginError
    from forgeml.plugins import generate_plugin_scaffold

    try:
        project_dir = generate_plugin_scaffold(name, output_dir)
        success(f"Plugin scaffold created: {project_dir}")
    except PluginError as exc:
        error(str(exc))
        raise typer.Exit(1)
