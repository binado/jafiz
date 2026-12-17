from pathlib import Path
from typing import Any

import pytest

import stashed


class AlternateFormat(stashed.PickleZipBackend):
    suffix = ".alternate.zip"


def test_backend_scopes_entry_operations(tmp_path: Path) -> None:
    def compute(x: int) -> int:
        return x

    default = stashed.cache(compute, directory=tmp_path)
    explicit = stashed.cache(
        compute, directory=tmp_path, backend=stashed.PickleZipBackend()
    )
    alternate = stashed.cache(compute, directory=tmp_path, backend=AlternateFormat())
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
    class UnsafeFormat(stashed.PickleZipBackend):
        suffix = ".data/../../other"

    def compute() -> None:
        pass

    with pytest.raises(ValueError, match="backend suffix"):
        stashed.cache(compute, directory=tmp_path, backend=UnsafeFormat())


def _compute() -> None:
    pass


@pytest.mark.parametrize(
    "backend", [stashed.PickleZipBackend, None, "zip", object()], ids=repr
)
def test_invalid_backend_raises_at_decoration(tmp_path: Path, backend: Any) -> None:
    with pytest.raises(TypeError, match="backend must be an instance"):
        stashed.cache(_compute, directory=tmp_path, backend=backend)


def test_non_string_backend_suffix_raises_at_decoration(tmp_path: Path) -> None:
    class BadSuffix:
        suffix: Any = 3

        def validate_result(self, result: Any, /) -> None: ...
        def write_entry(self, path: Path, result: Any, digest: str, /) -> None: ...
        def read_entry(self, path: Path, digest: str, /) -> Any: ...

    with pytest.raises(TypeError, match="suffix must be a str"):
        stashed.cache(_compute, directory=tmp_path, backend=BadSuffix())


def test_entry_deleted_before_read_is_a_miss(tmp_path: Path) -> None:
    calls = 0

    class DeletedBeforeRead(stashed.PickleZipBackend):
        def read_entry(self, path: Path, expected_argument_digest: str, /) -> object:
            path.unlink()
            return super().read_entry(path, expected_argument_digest)

    @stashed.cache(directory=tmp_path, backend=DeletedBeforeRead())
    def compute() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert compute() == 1
    assert compute() == 2


def test_other_file_not_found_from_backend_is_not_a_miss(tmp_path: Path) -> None:
    calls = 0

    class SidecarMissing(stashed.PickleZipBackend):
        def read_entry(self, path: Path, expected_argument_digest: str, /) -> object:
            raise FileNotFoundError("sidecar")

    @stashed.cache(directory=tmp_path, backend=SidecarMissing())
    def compute() -> int:
        nonlocal calls
        calls += 1
        return calls

    compute()
    with pytest.raises(FileNotFoundError, match="sidecar") as error:
        compute()
    assert not isinstance(error.value, stashed.CacheFileNotFoundError)
    assert calls == 1
