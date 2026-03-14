"""DAG engine for pipeline step ordering.

Implements topological sort using Kahn's algorithm for determining
execution order and detecting circular dependencies.
"""

from __future__ import annotations

from collections import deque

from forgeml.config.pipeline import PipelineConfig, PipelineStep
from forgeml.exceptions import PipelineError


def topological_sort(config: PipelineConfig) -> list[PipelineStep]:
    """Sort pipeline steps in dependency order using Kahn's algorithm.

    Args:
        config: Pipeline configuration with steps and dependencies.

    Returns:
        List of steps in valid execution order.

    Raises:
        PipelineError: If circular dependencies are detected or
            a dependency references an undefined step.
    """
    steps_by_name: dict[str, PipelineStep] = {s.name: s for s in config.steps}

    # Validate that all depends_on references exist
    for step in config.steps:
        for dep in step.depends_on:
            if dep not in steps_by_name:
                raise PipelineError(f"Step '{step.name}' depends on undefined step '{dep}'.")

    # Build adjacency list and in-degree count
    in_degree: dict[str, int] = {s.name: 0 for s in config.steps}
    dependents: dict[str, list[str]] = {s.name: [] for s in config.steps}

    for step in config.steps:
        for dep in step.depends_on:
            dependents[dep].append(step.name)
            in_degree[step.name] += 1

    # Kahn's algorithm
    queue: deque[str] = deque()
    for name, degree in in_degree.items():
        if degree == 0:
            queue.append(name)

    sorted_names: list[str] = []
    while queue:
        current = queue.popleft()
        sorted_names.append(current)
        for dependent in dependents[current]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    if len(sorted_names) != len(config.steps):
        # Find the cycle
        remaining = [s.name for s in config.steps if s.name not in sorted_names]
        raise PipelineError(f"Circular dependency detected among steps: {', '.join(remaining)}")

    return [steps_by_name[name] for name in sorted_names]


def get_execution_plan(config: PipelineConfig) -> list[dict[str, str | list[str]]]:
    """Generate a human-readable execution plan.

    Args:
        config: Pipeline configuration.

    Returns:
        List of dicts with step info for display.
    """
    ordered_steps = topological_sort(config)
    plan: list[dict[str, str | list[str]]] = []

    for i, step in enumerate(ordered_steps, 1):
        entry: dict[str, str | list[str]] = {
            "order": str(i),
            "name": step.name,
            "command": step.command,
            "args": step.args,
        }
        if step.depends_on:
            entry["depends_on"] = step.depends_on
        if step.when:
            entry["when"] = step.when
        plan.append(entry)

    return plan


def get_parallel_groups(config: PipelineConfig) -> list[list[PipelineStep]]:
    """Group steps into parallelisable execution layers.

    Steps in the same group have all their dependencies satisfied by
    previous groups, so they could theoretically run in parallel.

    Args:
        config: Pipeline configuration.

    Returns:
        List of groups, where each group is a list of steps that can
        run concurrently.
    """
    steps_by_name: dict[str, PipelineStep] = {s.name: s for s in config.steps}

    # First validate ordering is possible
    topological_sort(config)

    completed: set[str] = set()
    remaining = set(steps_by_name.keys())
    groups: list[list[PipelineStep]] = []

    while remaining:
        # Find steps whose dependencies are all completed
        ready = [
            name
            for name in remaining
            if all(dep in completed for dep in steps_by_name[name].depends_on)
        ]

        if not ready:
            raise PipelineError("Unable to make progress — possible circular dependency.")

        groups.append([steps_by_name[name] for name in sorted(ready)])
        completed.update(ready)
        remaining -= set(ready)

    return groups
