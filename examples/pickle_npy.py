"""Experimental result backend for cache directories you control and trust.

Pickle can execute arbitrary code when loaded. Only read entries written by
trusted processes, in directories protected from untrusted writers. Result
classes must remain importable under the same names on cache hits.
"""

import pickle
from pathlib import Path
from typing import IO, Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from thunk import DigestMismatchError, StorageFormatError, ValueTypeError

_MANIFEST = "argument-digest-v1"


class _ArrayPickler(pickle.Pickler):
    def __init__(self, stream: IO[bytes]) -> None:
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.arrays: dict[int, tuple[str, np.ndarray]] = {}

    def persistent_id(self, value: Any) -> str | None:
        if type(value) is not np.ndarray:
            return None
        if value.dtype.hasobject:
            raise ValueTypeError("result: object-dtype arrays cannot be saved as NPY")
        key = id(value)
        if key not in self.arrays:
            self.arrays[key] = (f"arrays/{len(self.arrays)}.npy", value)
        return self.arrays[key][0]


class _ArrayUnpickler(pickle.Unpickler):
    def __init__(self, stream: IO[bytes], archive: ZipFile) -> None:
        super().__init__(stream)
        self.archive = archive
        self.arrays: dict[str, np.ndarray] = {}

    def persistent_load(self, name: str) -> np.ndarray:
        if name not in self.arrays:
            with self.archive.open(name) as stream:
                self.arrays[name] = np.load(stream, allow_pickle=False)
        return self.arrays[name]


class PickleNpyBackend:
    """Store pickle metadata and NPY arrays in one ZIP archive per result.

    Plain ndarrays use NPY. Other objects, including ndarray subclasses, use
    standard pickle. Bump the cache version when a pickled class changes.
    """

    suffix = ".pickle-npy.zip"

    def validate_result(self, result: Any) -> None:
        """Check picklability when writing, without serializing results twice."""

    def write_entry(self, path: Path, result: Any, argument_digest: str) -> None:
        with ZipFile(path, "w") as archive:
            archive.writestr(_MANIFEST, argument_digest)
            try:
                with archive.open("result.pkl", "w", force_zip64=True) as stream:
                    pickler = _ArrayPickler(stream)
                    pickler.dump(result)
            except (pickle.PicklingError, AttributeError, TypeError) as exc:
                raise ValueTypeError(f"result: cannot pickle value: {exc}") from exc
            for name, array in pickler.arrays.values():
                with archive.open(name, "w", force_zip64=True) as stream:
                    np.save(stream, array, allow_pickle=False)

    def read_entry(self, path: Path, expected_argument_digest: str) -> Any:
        try:
            with ZipFile(path) as archive:
                if archive.read(_MANIFEST) != expected_argument_digest.encode("ascii"):
                    raise DigestMismatchError(f"{path}: argument digest mismatch")
                with archive.open("result.pkl") as stream:
                    return _ArrayUnpickler(stream, archive).load()
        except DigestMismatchError:
            raise
        except (
            BadZipFile,
            KeyError,
            ValueError,
            pickle.UnpicklingError,
            EOFError,
        ) as exc:
            raise StorageFormatError(f"{path}: unreadable pickle-NPY entry") from exc
