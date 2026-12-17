"""Persistent disk memoization for scientific Python functions."""

from importlib.metadata import version

from ._backend import Backend, HDF5Backend
from ._cache import CachedFunction, cache
from ._entries import CacheInfo
from ._errors import (
    CacheFileNotFoundError,
    DigestMismatchError,
    StashedError,
    StorageFormatError,
    ValueTypeError,
)
from ._pickle_zip import PickleZipBackend

__version__ = version("stashed")

__all__ = [
    "Backend",
    "CacheFileNotFoundError",
    "CachedFunction",
    "CacheInfo",
    "DigestMismatchError",
    "HDF5Backend",
    "PickleZipBackend",
    "StorageFormatError",
    "StashedError",
    "ValueTypeError",
    "__version__",
    "cache",
]
