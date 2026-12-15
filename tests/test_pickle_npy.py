from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from zipfile import ZipFile

import numpy as np
import pytest

from thunk import DigestMismatchError, ValueTypeError, cache

if TYPE_CHECKING:
    from examples.pickle_npy import PickleNpyBackend


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> PickleNpyBackend:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.pickle_npy import PickleNpyBackend

    return PickleNpyBackend()


class _Series(NamedTuple):
    name: str
    values: np.ndarray


@dataclass(frozen=True)
class _Report:
    series: _Series
    values: np.ndarray


def test_pickle_npy_cache_hit_restores_result_types(
    tmp_path: Path, backend: PickleNpyBackend
) -> None:
    calls = 0

    def compute(scale: int) -> _Report:
        nonlocal calls
        calls += 1
        values = scale * np.arange(6, dtype=np.int16).reshape(2, 3)
        return _Report(_Series("samples", values), values)

    cached = cache(directory=tmp_path, backend=backend)(compute)
    first = cached(3)
    restored = cache(directory=tmp_path, backend=type(backend)())(compute)(3)

    assert calls == 1
    assert type(restored) is _Report
    assert type(restored.series) is _Series
    assert restored.series.name == "samples"
    assert restored.series.values is restored.values
    np.testing.assert_array_equal(restored.values, first.values, strict=True)

    (entry,) = tmp_path.rglob("*.pickle-npy.zip")
    with ZipFile(entry) as archive:
        assert [name for name in archive.namelist() if name.endswith(".npy")] == [
            "arrays/0.npy"
        ]
        with archive.open("arrays/0.npy") as stream:
            np.testing.assert_array_equal(
                np.load(stream, allow_pickle=False), first.values, strict=True
            )


def test_pickle_npy_rejects_entry_for_another_digest(
    tmp_path: Path, backend: PickleNpyBackend
) -> None:
    entry = tmp_path / "entry.zip"
    backend.write_entry(entry, "value", "0" * 64)

    with pytest.raises(DigestMismatchError, match="argument digest mismatch"):
        backend.read_entry(entry, "1" * 64)


def test_pickle_npy_failed_refresh_preserves_existing_entry(
    tmp_path: Path, backend: PickleNpyBackend
) -> None:
    use_object_dtype = False

    @cache(directory=tmp_path, backend=backend)
    def compute() -> np.ndarray:
        return np.array([1], dtype=object if use_object_dtype else np.int16)

    first = compute()
    use_object_dtype = True
    with pytest.raises(ValueTypeError, match="object-dtype"):
        compute.refresh()

    np.testing.assert_array_equal(compute(), first, strict=True)
    assert list(tmp_path.rglob("*.tmp")) == []
