"""Rich progress wrappers for model loading."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def rich_model_loading(label: str = "Loading model") -> Iterator[None]:
    """Replace tqdm with a Rich progress bar during model loading.

    Patches ``tqdm.auto.tqdm`` so that calls from transformers/peft/accelerate
    route into a single in-place Rich progress bar instead of spamming lines.
    """
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
    )

    from forgeml.cli.console import console

    progress = Progress(
        SpinnerColumn(),
        TextColumn(f"[bold cyan]{label}"),
        BarColumn(complete_style="cyan", finished_style="green"),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("({task.completed}/{task.total})"),
        TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[layer]}[/dim]"),
        console=console,
        transient=True,
    )

    task_id = None

    # Save originals
    import tqdm as tqdm_mod
    import tqdm.auto as tqdm_auto

    orig_tqdm = tqdm_auto.tqdm
    orig_tqdm_tqdm = tqdm_mod.tqdm

    class RichTqdmShim:
        """Drop-in tqdm replacement that drives a Rich Progress bar."""

        def __init__(self, iterable=None, *, total=None, desc=None, **kwargs):
            nonlocal task_id
            self._iterable = iterable
            total = total or (len(iterable) if iterable and hasattr(iterable, "__len__") else 0)
            if task_id is None:
                task_id = progress.add_task(desc or label, total=total, layer="")
            else:
                progress.reset(task_id, total=total)
            self._n = 0

        def __iter__(self):
            if self._iterable is None:
                return
            for item in self._iterable:
                yield item
                self._n += 1
                progress.update(task_id, completed=self._n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update(self, n=1):
            self._n += n
            progress.update(task_id, completed=self._n)

        def set_postfix_str(self, s, refresh=True):
            # Extract layer name from "Materializing param=model.layers.X.Y"
            layer = s
            if "param=" in s:
                layer = s.split("param=", 1)[1]
                # Shorten: "model.layers.5.self_attn.q_proj.weight" -> "layers.5...q_proj"
                parts = layer.split(".")
                if len(parts) > 3:
                    layer = f"{parts[1]}.{parts[2]}...{parts[-2]}"
            progress.update(task_id, layer=layer)

        def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
            if ordered_dict:
                self.set_postfix_str(str(ordered_dict))

        def set_description(self, desc=None, refresh=True):
            pass

        def set_description_str(self, desc=None, refresh=True):
            pass

        def close(self):
            pass

        def refresh(self):
            pass

        @property
        def n(self):
            return self._n

        @n.setter
        def n(self, value):
            self._n = value
            if task_id is not None:
                progress.update(task_id, completed=value)

    # Patch + suppress HF Hub progress bars as fallback
    prev_disable = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    tqdm_auto.tqdm = RichTqdmShim
    tqdm_mod.tqdm = RichTqdmShim

    progress.start()
    try:
        yield
    finally:
        progress.stop()
        tqdm_auto.tqdm = orig_tqdm
        tqdm_mod.tqdm = orig_tqdm_tqdm
        if prev_disable is None:
            os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
        else:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = prev_disable
