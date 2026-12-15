import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pytest

from jafiz import (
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

    with pytest.raises(DigestMismatchError, match="argument_digest mismatch"):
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


def _write_zip(
    entry: Path,
    payload: bytes,
    *,
    names: tuple[str, ...] = ("result.pkl",),
    compression: int = ZIP_STORED,
) -> None:
    with ZipFile(entry, "w", compression=compression) as archive:
        archive.comment = b"thunk-pickle-zip-v1:" + b"0" * 64
        for name in names:
            archive.writestr(name, payload)


def test_pickle_zip_rejects_garbage_archive(tmp_path: Path) -> None:
    entry = tmp_path / "entry.zip"
    entry.write_bytes(b"garbage")
    with pytest.raises(StorageFormatError, match="entry.zip.*not a zip file"):
        PickleZipBackend().read_entry(entry, "0" * 64)


@pytest.mark.parametrize(
    ("names", "compression"),
    [
        (("wrong.pkl",), ZIP_STORED),
        (("result.pkl", "extra"), ZIP_STORED),
        (("result.pkl",), ZIP_DEFLATED),
    ],
)
def test_pickle_zip_rejects_invalid_members(
    tmp_path: Path, names: tuple[str, ...], compression: int
) -> None:
    entry = tmp_path / "entry.zip"
    _write_zip(entry, pickle.dumps(None), names=names, compression=compression)
    with pytest.raises(StorageFormatError, match="invalid pickle ZIP member"):
        PickleZipBackend().read_entry(entry, "0" * 64)


@pytest.mark.parametrize("payload", [b"!", b"", b"\x80\x05\x8e" + b"\xff" * 8 + b"."])
def test_pickle_zip_rejects_malformed_pickle(tmp_path: Path, payload: bytes) -> None:
    entry = tmp_path / "entry.zip"
    _write_zip(entry, payload)
    with pytest.raises(StorageFormatError, match="entry.zip.*pickle") as error:
        PickleZipBackend().read_entry(entry, "0" * 64)
    assert str(error.value.__cause__) in str(error.value)


def test_pickle_zip_rejects_trailing_data(tmp_path: Path) -> None:
    entry = tmp_path / "entry.zip"
    _write_zip(entry, pickle.dumps("value", protocol=5) + b"extra")
    with pytest.raises(StorageFormatError, match="trailing data"):
        PickleZipBackend().read_entry(entry, "0" * 64)


def test_pickle_zip_checks_crc_before_restore(tmp_path: Path) -> None:
    backend = PickleZipBackend()
    entry = tmp_path / "entry.zip"
    digest = "0" * 64
    # The first object's restore hook raises if unpickling starts before EOF.
    backend.write_entry(entry, (_MissingOnLoad(), b"x" * 131072 + b"tail"), digest)
    entry.write_bytes(entry.read_bytes().replace(b"tail", b"fail"))

    with pytest.raises(StorageFormatError, match="Bad CRC"):
        backend.read_entry(entry, digest)


def test_pickle_zip_missing_class_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "entry.zip"
    backend = PickleZipBackend()
    backend.write_entry(entry, _MissingOnLoad(), "0" * 64)
    monkeypatch.delattr(sys.modules[__name__], "_MissingOnLoad")
    with pytest.raises(AttributeError, match="_MissingOnLoad"):
        backend.read_entry(entry, "0" * 64)


@pytest.mark.parametrize("exception", [RuntimeError, ValueError])
def test_pickle_zip_hook_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exception: type[Exception]
) -> None:
    def restore(self: _MissingOnLoad, state: bool) -> None:
        raise exception("restore failed")

    monkeypatch.setattr(_MissingOnLoad, "__setstate__", restore)
    entry = tmp_path / "entry.zip"
    backend = PickleZipBackend()
    backend.write_entry(entry, _MissingOnLoad(), "0" * 64)
    with pytest.raises(exception, match="restore failed") as error:
        backend.read_entry(entry, "0" * 64)
    assert type(error.value) is exception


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


def test_pickle_zip_failed_first_write(tmp_path: Path) -> None:
    @cache(directory=tmp_path, backend=PickleZipBackend())
    def compute() -> object:
        return lambda: None

    with pytest.raises(ValueTypeError, match="compute.*cannot pickle"):
        compute()
    assert not compute.path().exists()
    assert list(tmp_path.rglob("*.tmp")) == []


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
