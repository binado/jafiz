"""Persistent disk memoization for scientific Python functions."""

from importlib.metadata import version

from ._backend import Backend, HDF5Backend
from ._cache import CachedFunction, cache
from ._entries import CacheInfo
from ._errors import (
    DigestMismatchError,
    StorageFormatError,
    ThunkError,
    ValueTypeError,
)

__version__ = version("thunk")

__all__ = [
    "Backend",
    "CachedFunction",
    "CacheInfo",
    "DigestMismatchError",
    "HDF5Backend",
    "StorageFormatError",
    "ThunkError",
    "ValueTypeError",
    "__version__",
    "cache",
]
