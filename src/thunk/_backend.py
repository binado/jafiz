"""Single-file result storage for cached functions."""

from pathlib import Path
from typing import Any, Protocol

from . import _storage, _values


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
        """Write and close the supplied temporary file. Thunk publishes it."""
        ...

    def read_entry(self, path: Path, expected_argument_digest: str, /) -> Any:
        """Restore and verify a result. Reserve FileNotFoundError for missing entries."""
        ...


class HDF5Backend:
    """Default storage for thunk's supported scientific values."""

    suffix = ".h5"
    validate_result = staticmethod(_values.validate_result)
    write_entry = staticmethod(_storage.write_entry)
    read_entry = staticmethod(_storage.read_entry)


DEFAULT_BACKEND: Backend = HDF5Backend()
