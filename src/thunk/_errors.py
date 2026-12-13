"""Exception hierarchy for thunk."""

__all__ = ["DigestMismatchError", "StorageFormatError", "ThunkError", "ValueTypeError"]


class ThunkError(Exception):
    """Base class for runtime domain errors raised deliberately by thunk.

    Decoration-time configuration errors and call-binding mismatches raise
    standard :exc:`TypeError` or :exc:`ValueError` instead.
    """


class ValueTypeError(ThunkError, TypeError):
    """A runtime input or output value cannot be hashed, stored, or restored.

    Subclasses both :exc:`ThunkError` and :exc:`TypeError`. Error messages
    include the argument or nested result path where the failure occurred
    (for example ``x.inner.tags[1]`` or ``result['bad'][0]``).
    """


class StorageFormatError(ThunkError, ValueError):
    """A cache entry is unreadable, malformed, or uses an unsupported format version.

    Subclasses both :exc:`ThunkError` and :exc:`ValueError`. Also raised when a
    cache namespace or version path traverses a symbolic link or escapes the
    configured cache root.
    """


class DigestMismatchError(ThunkError, ValueError):
    """A stored argument or result digest disagrees with the expected value.

    Subclasses both :exc:`ThunkError` and :exc:`ValueError`. Raised when a
    cache file was swapped with another entry or modified on disk; ``thunk``
    propagates the error instead of silently recomputing.
    """
