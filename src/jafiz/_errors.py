"""Exception hierarchy for jafiz."""

__all__ = [
    "CacheFileNotFoundError",
    "DigestMismatchError",
    "StorageFormatError",
    "JafizError",
    "ValueTypeError",
]


class JafizError(Exception):
    """Base class for runtime domain errors raised deliberately by jafiz.

    Decoration-time configuration errors and call-binding mismatches raise
    standard :exc:`TypeError` or :exc:`ValueError` instead.
    """


class ValueTypeError(JafizError, TypeError):
    """A runtime input or output value cannot be hashed, stored, or restored.

    Subclasses both :exc:`JafizError` and :exc:`TypeError`. Error messages
    include the argument or nested result path where the failure occurred
    (for example ``x.inner.tags[1]`` or ``result['bad'][0]``).
    """


class StorageFormatError(JafizError, ValueError):
    """A cache entry is unreadable, malformed, or uses an unsupported format version.

    Subclasses both :exc:`JafizError` and :exc:`ValueError`. Also raised when a
    cache namespace or version path traverses a symbolic link or escapes the
    configured cache root.
    """


class DigestMismatchError(JafizError, ValueError):
    """A stored argument or result digest disagrees with the expected value.

    Subclasses both :exc:`JafizError` and :exc:`ValueError`. Raised when a
    cache file was swapped with another entry or modified on disk; ``jafiz``
    propagates the error instead of silently recomputing.
    """


class CacheFileNotFoundError(JafizError, FileNotFoundError):
    """A backend found no cache entry file at the requested path.

    Subclasses both :exc:`JafizError` and :exc:`FileNotFoundError`. Backends raise
    it from ``read_entry`` when the entry file itself is missing, for example
    because it was deleted after the existence check. ``jafiz`` treats it as a
    cache miss and recomputes. Any other :exc:`FileNotFoundError` raised while
    restoring a result propagates instead of being mistaken for a miss.
    """
