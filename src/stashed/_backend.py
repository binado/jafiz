"""Single-file result storage for cached functions."""

from pathlib import Path
from typing import Any, Protocol

from . import _values
from ._pickle_zip import PickleZipBackend


class Backend(Protocol):
    """Store one result per file. Implementations need not inherit this protocol."""

    @property
    def suffix(self) -> str:
        """Stable filename extension including the dot, unique to this format."""
        ...

    def validate_result(self, result: Any, /) -> None:
        """Perform any preflight checks. Serialization may also reject results."""
        ...

    def write_entry(self, path: Path, result: Any, argument_digest: str, /) -> None:
        """Write and close the supplied temporary file. Stashed publishes it."""
        ...

    def read_entry(self, path: Path, expected_argument_digest: str, /) -> Any:
        """Restore and verify a result.

        Raise CacheFileNotFoundError only when the entry file is missing. Stashed
        treats that as a cache miss, and propagates every other exception.
        """
        ...


class HDF5Backend:
    """HDF5 storage for scientific values. Requires the hdf5 extra."""

    suffix = ".h5"
    validate_result = staticmethod(_values.validate_result)

    def __init__(self) -> None:
        try:
            from . import _storage
        except ModuleNotFoundError as exc:
            if exc.name != "h5py":
                raise
            raise ImportError(
                "HDF5Backend requires h5py. Install 'stashed[hdf5]'."
            ) from exc

        self._storage = _storage

    def write_entry(self, path: Path, result: Any, argument_digest: str, /) -> None:
        self._storage.write_entry(path, result, argument_digest)

    def read_entry(self, path: Path, expected_argument_digest: str, /) -> Any:
        return self._storage.read_entry(path, expected_argument_digest)


DEFAULT_BACKEND: Backend = PickleZipBackend()
