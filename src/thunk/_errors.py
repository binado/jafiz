"""Exception hierarchy for thunk."""


class ThunkError(Exception):
    """Base class for runtime errors raised deliberately by thunk."""


class ValueTypeError(ThunkError, TypeError):
    """A runtime input or output value cannot be hashed, stored, or restored."""


class StorageFormatError(ThunkError, ValueError):
    """A cache entry is unreadable, malformed, or uses an unsupported format version."""


class DigestMismatchError(ThunkError, ValueError):
    """A stored argument or result digest disagrees with the expected value."""
