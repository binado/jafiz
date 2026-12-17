"""Static typing checks verified by `ty check` and runtime assertions."""

from pathlib import Path
from typing import assert_type

import numpy as np
import pytest

import stashed


def test_decorator_forms_and_methods_preserve_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    @stashed.cache
    def bare(x: np.ndarray, *, window: int = 4) -> tuple[np.ndarray, float]:
        return x, float(window)

    @stashed.cache()
    def empty_parens(n: int) -> str:
        return str(n)

    @stashed.cache(directory=tmp_path / "cfg", version="2", ignore=("verbose",))
    def configured(x: int, *, scale: float = 1.0, verbose: bool = False) -> float:
        return x * scale

    def raw(a: int, b: str = "x") -> list[str]:
        return [b] * a

    wrapped = stashed.cache(raw, directory=tmp_path / "wrap", version="1")

    x = np.arange(4, dtype=np.float64)
    assert_type(bare(x, window=2), tuple[np.ndarray, float])
    assert_type(bare.refresh(x, window=2), tuple[np.ndarray, float])
    assert_type(bare.exists(x, window=2), bool)
    assert_type(bare.path(x, window=2), Path)
    assert_type(bare.invalidate(x, window=2), bool)
    info = assert_type(bare.cache_info(), stashed.CacheInfo)
    assert_type(info.entries, int)
    assert_type(info.size_bytes, int)
    assert_type(bare.clear(), None)

    assert_type(empty_parens(3), str)
    assert_type(configured(2, scale=1.5, verbose=True), float)
    assert_type(configured.refresh(2, scale=1.5), float)
    assert_type(configured.exists(2), bool)
    assert_type(configured.path(2), Path)

    assert_type(wrapped(2, b="k"), list[str])
    assert_type(wrapped.refresh(2, b="k"), list[str])
    assert_type(wrapped.exists(2), bool)
    assert_type(wrapped.path(2), Path)
    assert_type(wrapped.__wrapped__(2, b="k"), list[str])
    assert_type(wrapped.__name__, str)
    assert_type(wrapped.__qualname__, str)
    assert_type(wrapped.__module__, str)
    assert_type(wrapped.__doc__, str | None)

    # Parameter names and types are checked by ty on calls and management methods.
    with pytest.raises(TypeError):
        bare(x, unknown=1)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        configured.path(2, bogus=True)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        wrapped.exists()  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        wrapped.refresh(2, extra=1)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        configured.invalidate(2, bogus=True)  # ty: ignore[unknown-argument]
