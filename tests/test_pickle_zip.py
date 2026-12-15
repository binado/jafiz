import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest

from thunk import (
    DigestMismatchError,
    PickleZipBackend,
    StorageFormatError,
    ValueTypeError,
    cache,
)


class _Series(NamedTuple):
    name: str
    values: np.ndarray


@dataclass(frozen=True)
class _Report:
    series: _Series
    values: np.ndarray


class _MissingOnLoad:
    def __getstate__(self) -> bool:
        return True

    def __setstate__(self, state: bool) -> None:
        raise FileNotFoundError("missing while restoring")


def test_pickle_zip_cache_hit_restores_result_types(tmp_path: Path) -> None:
    calls = 0

    def compute(scale: int) -> _Report:
        nonlocal calls
        calls += 1
        values = np.array([scale, "samples"], dtype=object)
        return _Report(_Series("samples", values), values)

    cached = cache(directory=tmp_path, backend=PickleZipBackend())(compute)
    first = cached(3)
    restored = cache(directory=tmp_path, backend=PickleZipBackend())(compute)(3)

    assert calls == 1
    assert type(restored) is _Report
    assert type(restored.series) is _Series
    assert restored.series.name == "samples"
    assert restored.series.values is restored.values
    np.testing.assert_array_equal(restored.values, first.values, strict=True)

    entry = cached.path(3)
    assert entry.suffix == ".zip"
    with ZipFile(entry) as archive:
        (member,) = archive.infolist()
        assert member.filename == "result.pkl"
        assert member.compress_type == ZIP_STORED
        assert member.extract_version == 45
        with archive.open(member) as stream:
            assert stream.read(2) == b"\x80\x05"


def test_pickle_zip_rejects_entry_for_another_digest(tmp_path: Path) -> None:
    @cache(directory=tmp_path, backend=PickleZipBackend())
    def compute(x: int) -> int:
        return x

    compute(1)
    compute.path(1).replace(compute.path(2))

    with pytest.raises(DigestMismatchError, match="argument digest mismatch"):
        compute(2)


def test_pickle_zip_rejects_unknown_format(tmp_path: Path) -> None:
    backend = PickleZipBackend()
    entry = tmp_path / "entry.zip"
    digest = "0" * 64
    backend.write_entry(entry, "value", digest)
    with ZipFile(entry, "a") as archive:
        archive.comment = archive.comment.replace(b"-v1:", b"-v2:")

    with pytest.raises(StorageFormatError, match="unsupported pickle ZIP format"):
        backend.read_entry(entry, digest)


def test_pickle_zip_rejects_trailing_data(tmp_path: Path) -> None:
    backend = PickleZipBackend()
    entry = tmp_path / "entry.zip"
    digest = "0" * 64
    backend.write_entry(entry, "value", digest)
    with ZipFile(entry) as archive:
        comment = archive.comment

    with ZipFile(entry, "w") as archive:
        archive.comment = comment
        archive.writestr("result.pkl", pickle.dumps("value", protocol=5) + b"extra")

    with pytest.raises(StorageFormatError, match="trailing data"):
        backend.read_entry(entry, digest)


def test_pickle_zip_checks_crc(tmp_path: Path) -> None:
    backend = PickleZipBackend()
    entry = tmp_path / "entry.zip"
    digest = "0" * 64
    backend.write_entry(entry, "valid value", digest)
    entry.write_bytes(entry.read_bytes().replace(b"valid value", b"wrong value"))

    with pytest.raises(StorageFormatError) as error:
        backend.read_entry(entry, digest)
    assert "Bad CRC" in str(error.value.__cause__)


def test_pickle_zip_restore_error_is_not_a_cache_miss(tmp_path: Path) -> None:
    calls = 0

    @cache(directory=tmp_path, backend=PickleZipBackend())
    def compute() -> _MissingOnLoad:
        nonlocal calls
        calls += 1
        return _MissingOnLoad()

    compute()
    with pytest.raises(
        StorageFormatError, match="unreadable pickle ZIP entry"
    ) as error:
        compute()

    assert isinstance(error.value.__cause__, FileNotFoundError)
    assert calls == 1


def test_pickle_zip_failed_refresh_preserves_existing_entry(tmp_path: Path) -> None:
    fail = False

    @cache(directory=tmp_path, backend=PickleZipBackend())
    def compute() -> object:
        if fail:
            return lambda: None
        return "value"

    assert compute() == "value"
    fail = True
    with pytest.raises(ValueTypeError, match="cannot pickle"):
        compute.refresh()

    assert compute() == "value"
    assert list(tmp_path.rglob("*.tmp")) == []
