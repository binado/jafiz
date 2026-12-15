from pathlib import Path

import pytest

import thunk


class AlternateFormat(thunk.PickleZipBackend):
    suffix = ".alternate.zip"


def test_backend_scopes_entry_operations(tmp_path: Path) -> None:
    def compute(x: int) -> int:
        return x

    default = thunk.cache(compute, directory=tmp_path)
    explicit = thunk.cache(
        compute, directory=tmp_path, backend=thunk.PickleZipBackend()
    )
    alternate = thunk.cache(compute, directory=tmp_path, backend=AlternateFormat())
    assert default.path(1).suffix == ".zip"
    assert default(1) == 1
    assert explicit.exists(1)
    assert not alternate.exists(1)
    assert alternate.path(1) == default.path(1).with_suffix(".alternate.zip")
    assert alternate(1) == 1
    alternate.refresh(2)
    assert alternate.cache_info().entries == 2
    assert default.cache_info().entries == 1
    assert alternate.invalidate(1)
    assert default.exists(1)
    alternate.clear()
    assert alternate.cache_info().entries == 0
    assert default.exists(1)


def test_unsafe_backend_suffix(tmp_path: Path) -> None:
    class UnsafeFormat(thunk.PickleZipBackend):
        suffix = ".data/../../other"

    def compute() -> None:
        pass

    with pytest.raises(ValueError, match="backend suffix"):
        thunk.cache(compute, directory=tmp_path, backend=UnsafeFormat())
