"""Persistent disk memoization for scientific Python functions."""

from importlib.metadata import version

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
    "CachedFunction",
    "CacheInfo",
    "DigestMismatchError",
    "StorageFormatError",
    "ThunkError",
    "ValueTypeError",
    "__version__",
    "cache",
]
