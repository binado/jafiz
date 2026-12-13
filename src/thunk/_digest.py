"""Recursive length-framed SHA-256 hashing and runtime value validation."""

import dataclasses
import hashlib
import math
import struct
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import _jax
from ._errors import ValueTypeError

ARRAY_KINDS = frozenset("biufcUS")
NUMPY_SCALAR_DTYPES = {code: np.dtype(code) for code in "?bBhHiIlLqQefdgFDG"}
NUMPY_SCALAR_TYPES = frozenset(dtype.type for dtype in NUMPY_SCALAR_DTYPES.values())


def encode_utf8(value: str, path: str) -> bytes:
    """Encode a Python string as strict UTF-8, rejecting lone surrogates."""
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueTypeError(f"{path}: string is not valid UTF-8") from exc


def is_jax_array(value: Any) -> bool:
    """Check for jax.Array without importing JAX."""
    jax = sys.modules.get("jax")
    return jax is not None and isinstance(value, jax.Array)


class Hasher:
    """Length-framed, type-tagged SHA-256 encoder for runtime Python values."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()

    def _tag(self, tag: bytes) -> None:
        self._h.update(tag)

    def _uint64(self, value: int) -> None:
        self._h.update(struct.pack(">Q", value))

    def _blob(self, tag: bytes, data: bytes) -> None:
        self._h.update(tag)
        self._uint64(len(data))
        self._h.update(data)

    def feed_none(self) -> None:
        self._tag(b"N")

    def feed_bool(self, value: bool) -> None:
        self._blob(b"b", b"1" if value else b"0")

    def feed_int(self, value: int) -> None:
        raw = value.to_bytes((value.bit_length() + 8) // 8, "big", signed=True)
        self._blob(b"i", raw)

    def feed_float(self, value: float) -> None:
        canonical = math.nan if math.isnan(value) else value
        self._blob(b"f", struct.pack(">d", canonical))

    def feed_str(self, value: str, path: str) -> None:
        self._blob(b"s", encode_utf8(value, path))

    def _feed_array_payload(self, value: np.ndarray) -> None:
        dtype = value.dtype.newbyteorder("<")
        arr = np.asarray(value, dtype=dtype, order="C")
        self._blob(b"t", dtype.str.encode("ascii"))
        self._tag(b"S")
        self._uint64(arr.ndim)
        for dim in arr.shape:
            self._uint64(dim)
        self._tag(b"d")
        self._uint64(arr.nbytes)
        if arr.nbytes:
            self._h.update(memoryview(arr.reshape(-1).view(np.uint8)))

    def feed_numpy_array(self, value: np.ndarray, path: str) -> None:
        if value.dtype.kind not in ARRAY_KINDS:
            raise ValueTypeError(f"{path}: unsupported array dtype {value.dtype}")
        self._tag(b"A")
        self._feed_array_payload(value)

    def feed_numpy_scalar(self, value: np.generic) -> None:
        dtype = value.dtype.newbyteorder("<")
        self._blob(b"n", dtype.char.encode("ascii"))
        if dtype.char in "gG":
            # Extended-precision floats may contain uninitialized padding bytes.
            self._blob(b"t", dtype.str.encode("ascii"))
            self._blob(b"r", np.format_float_scientific(value.real).encode("ascii"))
            if dtype.kind == "c":
                self._blob(b"j", np.format_float_scientific(value.imag).encode("ascii"))
        else:
            self._feed_array_payload(np.asarray(value))

    def feed_jax_host(self, data: np.ndarray, implementation: str | None) -> None:
        if implementation is None:
            self._tag(b"J")
        else:
            self._tag(b"K")
            self._blob(b"p", implementation.encode("utf-8"))
        self._feed_array_payload(data)

    def feed_list_start(self, length: int) -> None:
        self._tag(b"L")
        self._uint64(length)

    def feed_list_end(self) -> None:
        self._tag(b"]")

    def feed_tuple_start(self, length: int) -> None:
        self._tag(b"T")
        self._uint64(length)

    def feed_tuple_end(self) -> None:
        self._tag(b")")

    def feed_dict_start(self, length: int) -> None:
        self._tag(b"D")
        self._uint64(length)

    def feed_dict_end(self) -> None:
        self._tag(b"}")

    def feed_dataclass_start(self, cls: type[Any], length: int, path: str) -> None:
        self._tag(b"C")
        self._blob(b"m", encode_utf8(cls.__module__, path))
        self._blob(b"q", encode_utf8(cls.__qualname__, path))
        self._uint64(length)

    def feed_dataclass_end(self) -> None:
        self._tag(b">")

    def feed(
        self,
        value: Any,
        path: str,
        *,
        allow_dataclass: bool = True,
        stack: tuple[int, ...] = (),
    ) -> None:
        if value is None:
            self.feed_none()
            return
        tp = type(value)
        if tp is bool:
            self.feed_bool(value)
            return
        if tp is int:
            self.feed_int(value)
            return
        if tp is float:
            self.feed_float(value)
            return
        if tp is str:
            self.feed_str(value, path)
            return
        if tp is np.ndarray:
            self.feed_numpy_array(value, path)
            return
        if tp in NUMPY_SCALAR_TYPES:
            self.feed_numpy_scalar(value)
            return
        if is_jax_array(value):
            data, implementation = _jax.to_host(value, path)
            self.feed_jax_host(data, implementation)
            return
        if tp is list or tp is tuple:
            if id(value) in stack:
                raise ValueTypeError(f"{path}: cycle in runtime value")
            next_stack = (*stack, id(value))
            if tp is list:
                self.feed_list_start(len(value))
            else:
                self.feed_tuple_start(len(value))
            for i, item in enumerate(value):
                self.feed(
                    item,
                    f"{path}[{i}]",
                    allow_dataclass=allow_dataclass,
                    stack=next_stack,
                )
            if tp is list:
                self.feed_list_end()
            else:
                self.feed_tuple_end()
            return
        if tp is dict:
            if id(value) in stack:
                raise ValueTypeError(f"{path}: cycle in runtime value")
            next_stack = (*stack, id(value))
            self.feed_dict_start(len(value))
            for k, item in value.items():
                if type(k) is not str:
                    raise ValueTypeError(f"{path}.<key>: expected str, got {k!r}")
                self.feed_str(k, f"{path}.<key>")
                self.feed(
                    item,
                    f"{path}[{k!r}]",
                    allow_dataclass=allow_dataclass,
                    stack=next_stack,
                )
            self.feed_dict_end()
            return
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            if not allow_dataclass:
                raise ValueTypeError(f"{path}: dataclass outputs are not supported")
            if id(value) in stack:
                raise ValueTypeError(f"{path}: cycle in runtime value")
            next_stack = (*stack, id(value))
            fields = dataclasses.fields(value)
            self.feed_dataclass_start(type(value), len(fields), path)
            for field in fields:
                field_path = f"{path}.{field.name}"
                try:
                    field_value = getattr(value, field.name)
                except AttributeError as exc:
                    raise ValueTypeError(
                        f"{field_path}: unset dataclass field"
                    ) from exc
                self.feed_str(field.name, field_path)
                self.feed(
                    field_value,
                    field_path,
                    allow_dataclass=allow_dataclass,
                    stack=next_stack,
                )
            self.feed_dataclass_end()
            return
        raise ValueTypeError(f"{path}: unsupported value type {tp.__name__}")

    def hexdigest(self) -> str:
        return self._h.hexdigest()


def digest_arguments(
    arguments: Mapping[str, Any], *, namespace: str = "", version: str = ""
) -> str:
    """Hash the function namespace, version, and bound arguments in signature order."""
    hasher = Hasher()
    hasher.feed_str(namespace, "namespace")
    hasher.feed_str(version, "version")
    hasher.feed_dict_start(len(arguments))
    for name, value in arguments.items():
        hasher.feed_str(name, name)
        hasher.feed(value, name, allow_dataclass=True)
    hasher.feed_dict_end()
    return hasher.hexdigest()


def digest_value(
    value: Any, *, path: str = "result", allow_dataclass: bool = False
) -> str:
    """Hash a single runtime value."""
    hasher = Hasher()
    hasher.feed(value, path, allow_dataclass=allow_dataclass)
    return hasher.hexdigest()


def validate_result(
    value: Any, path: str = "result", stack: tuple[int, ...] = ()
) -> None:
    """Validate a result value without copying arrays or transferring JAX devices."""
    if value is None:
        return
    tp = type(value)
    if tp in (bool, int, float) or tp in NUMPY_SCALAR_TYPES:
        return
    if tp is str:
        encode_utf8(value, path)
        return
    if tp is np.ndarray:
        if value.dtype.kind not in ARRAY_KINDS:
            raise ValueTypeError(f"{path}: unsupported array dtype {value.dtype}")
        return
    if is_jax_array(value):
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
