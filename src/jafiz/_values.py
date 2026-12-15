"""Validation and supported types for runtime values."""

import dataclasses
from typing import Any, TypeGuard

import numpy as np

from . import _jax
from ._errors import ValueTypeError

__all__ = [
    "encode_utf8",
    "is_numpy_scalar",
    "numpy_scalar_dtype",
    "validate_array",
    "validate_result",
]

_ARRAY_KINDS = frozenset("biufcUS")
_NUMPY_SCALAR_DTYPES = {code: np.dtype(code) for code in "?bBhHiIlLqQefdgFDG"}
_NUMPY_SCALAR_TYPES = frozenset(dtype.type for dtype in _NUMPY_SCALAR_DTYPES.values())


def encode_utf8(value: str, path: str) -> bytes:
    """Encode a Python string as strict UTF-8, rejecting lone surrogates."""
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueTypeError(f"{path}: string is not valid UTF-8") from exc


def is_numpy_scalar(value: object) -> TypeGuard[np.generic]:
    """Check whether the value is an exact supported NumPy scalar type."""
    return type(value) in _NUMPY_SCALAR_TYPES


def numpy_scalar_dtype(code: str) -> np.dtype | None:
    """Look up a supported NumPy scalar dtype by its single-character code."""
    return _NUMPY_SCALAR_DTYPES.get(code)


def validate_array(value: np.ndarray, path: str) -> None:
    """Require an ndarray dtype supported by hashing and storage."""
    if value.dtype.kind not in _ARRAY_KINDS:
        raise ValueTypeError(f"{path}: unsupported array dtype {value.dtype}")


def validate_result(
    value: Any, path: str = "result", stack: tuple[int, ...] = ()
) -> None:
    """Validate a result value without copying arrays or transferring JAX devices."""
    if value is None:
        return
    tp = type(value)
    if tp in (bool, int, float) or is_numpy_scalar(value):
        return
    if tp is str:
        encode_utf8(value, path)
        return
    if tp is np.ndarray:
        validate_array(value, path)
        return
    if _jax.is_array(value):
        _jax.validate(value, path)
        return
    if tp is list or tp is tuple:
        if id(value) in stack:
            raise ValueTypeError(f"{path}: cycle in runtime value")
        next_stack = (*stack, id(value))
        for i, item in enumerate(value):
            validate_result(item, f"{path}[{i}]", next_stack)
        return
    if tp is dict:
        if id(value) in stack:
            raise ValueTypeError(f"{path}: cycle in runtime value")
        next_stack = (*stack, id(value))
        for k, item in value.items():
            if type(k) is not str:
                raise ValueTypeError(f"{path}.<key>: expected str, got {k!r}")
            encode_utf8(k, f"{path}.<key>")
            validate_result(item, f"{path}[{k!r}]", next_stack)
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        raise ValueTypeError(f"{path}: dataclass outputs are not supported")
    raise ValueTypeError(f"{path}: unsupported value type {tp.__name__}")
