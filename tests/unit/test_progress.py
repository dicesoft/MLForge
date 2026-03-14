"""Tests for rich_model_loading progress utility."""

from __future__ import annotations

import tqdm
import tqdm.auto

from forgeml.utils.progress import rich_model_loading


class TestRichModelLoading:
    """Tests for the rich_model_loading context manager."""

    def test_patches_tqdm_and_restores(self) -> None:
        """tqdm.auto.tqdm is patched inside the context and restored after."""
        orig_tqdm = tqdm.auto.tqdm
        orig_tqdm_mod = tqdm.tqdm

        with rich_model_loading("Test loading"):
            # Inside: tqdm should be patched to the shim
            assert tqdm.auto.tqdm is not orig_tqdm
            assert tqdm.tqdm is not orig_tqdm_mod

        # Outside: originals restored
        assert tqdm.auto.tqdm is orig_tqdm
        assert tqdm.tqdm is orig_tqdm_mod

    def test_restores_on_exception(self) -> None:
        """tqdm is restored even if an exception occurs inside the context."""
        orig_tqdm = tqdm.auto.tqdm
        orig_tqdm_mod = tqdm.tqdm

        try:
            with rich_model_loading("Test loading"):
                raise ValueError("boom")
        except ValueError:
            pass

        assert tqdm.auto.tqdm is orig_tqdm
        assert tqdm.tqdm is orig_tqdm_mod

    def test_shim_iterable(self) -> None:
        """The tqdm shim correctly iterates over an iterable."""
        items = []
        with rich_model_loading("Test loading"):
            shim = tqdm.auto.tqdm([1, 2, 3], total=3)
            for item in shim:
                items.append(item)

        assert items == [1, 2, 3]

    def test_shim_manual_update(self) -> None:
        """The tqdm shim supports manual update() calls."""
        with rich_model_loading("Test loading"):
            shim = tqdm.auto.tqdm(total=10)
            shim.update(5)
            assert shim.n == 5
            shim.update(3)
            assert shim.n == 8

    def test_shim_set_postfix_str(self) -> None:
        """The tqdm shim handles set_postfix_str without error."""
        with rich_model_loading("Test loading"):
            shim = tqdm.auto.tqdm(total=10)
            # Should not raise
            shim.set_postfix_str("Materializing param=model.layers.5.self_attn.q_proj.weight")
            shim.set_postfix_str("simple string")

    def test_shim_context_manager(self) -> None:
        """The tqdm shim works as a context manager."""
        with rich_model_loading("Test loading"):
            with tqdm.auto.tqdm(total=5) as pbar:
                pbar.update(2)
                assert pbar.n == 2

    def test_shim_n_setter(self) -> None:
        """The tqdm shim supports setting .n directly."""
        with rich_model_loading("Test loading"):
            shim = tqdm.auto.tqdm(total=100)
            shim.n = 42
            assert shim.n == 42

    def test_shim_close_and_refresh(self) -> None:
        """The tqdm shim's close() and refresh() are no-ops."""
        with rich_model_loading("Test loading"):
            shim = tqdm.auto.tqdm(total=5)
            # Should not raise
            shim.close()
            shim.refresh()

    def test_hf_hub_env_var_restored(self) -> None:
        """HF_HUB_DISABLE_PROGRESS_BARS is set inside and restored after."""
        import os

        prev = os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
        try:
            with rich_model_loading("Test loading"):
                assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"

            # After exit, should be removed (was not set before)
            assert "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ
        finally:
            if prev is not None:
                os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = prev

    def test_hf_hub_env_var_preserved(self) -> None:
        """If HF_HUB_DISABLE_PROGRESS_BARS was already set, it's restored."""
        import os

        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        try:
            with rich_model_loading("Test loading"):
                assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"

            assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "0"
        finally:
            os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
