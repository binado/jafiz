"""Single-entry HDF5 storage for cached function results."""

import json
import math
import re
from numbers import Integral
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from . import _jax
from ._digest import Hasher
from ._errors import (
    CacheFileNotFoundError,
    DigestMismatchError,
    StashedError,
    StorageFormatError,
    ValueTypeError,
)
from ._values import is_numpy_scalar, numpy_scalar_dtype

__all__ = ["read_entry", "write_entry"]

FORMAT_VERSION = 1
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NONFINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
_SCALAR_TYPES = {tp.__name__: tp for tp in (bool, int, float, str)}


def _attr(obj: Any, name: str, where: Any) -> Any:
    try:
        value = obj.attrs[name]
    except KeyError:
        raise StorageFormatError(f"{where}: missing attribute {name!r}") from None
    return value.decode() if isinstance(value, bytes) else value


def _require_hex64(value: Any, where: Any, name: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise StorageFormatError(f"{where}: invalid {name}")
    return value


def _write_scalar(parent: h5py.Group, name: str, value: Any) -> None:
    group = _group(parent, name, "scalar")
    group.attrs["type"] = type(value).__name__
    if type(value) is float and not math.isfinite(value):
        value = (
            "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        )
    group.attrs["value"] = json.dumps(value, allow_nan=False)


def _read_scalar(g: h5py.Group, where: str) -> Any:
    type_name = _attr(g, "type", where)
    if not isinstance(type_name, str):
        raise StorageFormatError(f"{where}: malformed scalar type {type_name!r}")
    tp = _SCALAR_TYPES.get(type_name)
    if tp is None:
        raise StorageFormatError(f"{where}: unknown scalar type {type_name!r}")
    raw = _attr(g, "value", where)
    if not isinstance(raw, str):
        raise StorageFormatError(f"{where}: malformed scalar value")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StorageFormatError(f"{where}: malformed scalar value") from exc
    if tp is float and isinstance(value, str) and value in _NONFINITE:
        return _NONFINITE[value]
    if type(value) is not tp:
        raise StorageFormatError(
            f"{where}: stored {type(value).__name__} where {tp.__name__} is expected"
        )
    return value


def _write_array(parent: h5py.Group, name: str, value: np.ndarray) -> None:
    if value.dtype.kind == "U":
        arr = np.asarray(value, order="C")
        nchar = max(arr.dtype.itemsize // 4, 1)
        codes = (
            np.asarray(arr.astype(f"<U{nchar}", copy=False), order="C")
            .reshape(-1)
            .view("<u4")
            .reshape((*arr.shape, nchar))
        )
        ds = parent.create_dataset(name, data=codes)
        ds.attrs["numpy_dtype"] = arr.dtype.str
    else:
        parent.create_dataset(name, data=value)


def _read_array(ds: h5py.Dataset, where: str) -> np.ndarray:
    if ds.dtype.kind == "O":
        raise StorageFormatError(
            f"{where}: object/variable-length datasets are unsupported"
        )
    if ds.shape is None:
        raise StorageFormatError(f"{where}: null array dataset")
    data = np.asarray(ds[()], dtype=ds.dtype)
    if "numpy_dtype" in ds.attrs:
        raw_dtype = _attr(ds, "numpy_dtype", where)
        if not isinstance(raw_dtype, str):
            raise StorageFormatError(f"{where}: malformed unicode dtype")
        try:
            dtype = np.dtype(raw_dtype)
        except TypeError as exc:
            raise StorageFormatError(f"{where}: malformed unicode dtype") from exc
        if dtype.kind != "U" or data.dtype != np.dtype("<u4") or data.ndim < 1:
            raise StorageFormatError(f"{where}: malformed unicode array")
        if data.shape[-1] < 1 or data.shape[-1] != max(dtype.itemsize // 4, 1):
            raise StorageFormatError(f"{where}: malformed unicode width")
        shape = data.shape[:-1]
        nchar = data.shape[-1]
        native = np.asarray(data, order="C").reshape(-1).view(f"<U{nchar}")
        return native.astype(dtype).reshape(shape)
    if data.dtype.kind not in "biufcS":
        raise StorageFormatError(f"{where}: unsupported dtype {data.dtype}")
    return data


def _group(parent: h5py.Group, name: str, kind: str) -> h5py.Group:
    g = parent.create_group(name)
    g.attrs["kind"] = kind
    return g


def _indexed(g: h5py.Group, where: str) -> list[Any]:
    names = list(g.keys())
    for n in names:
        if not (n.isascii() and n.isdigit() and str(int(n)) == n):
            raise StorageFormatError(f"{where}: malformed child index {n!r}")
        if not isinstance(g.get(n, getlink=True), h5py.HardLink):
            raise StorageFormatError(f"{where}: non-hard link at index {n!r}")
    order = sorted(names, key=int)
    if [int(n) for n in order] != list(range(len(order))):
        raise StorageFormatError(f"{where}: child indices have gaps or duplicates")
    return [g[n] for n in order]


class _Writer:
    def __init__(self) -> None:
        self._hasher = Hasher()
        self._ancestors: set[int] = set()

    def write(self, file: h5py.File, result: Any, argument_digest: str) -> None:
        self._write_node(file, "result", result, "result")
        file.attrs["format_version"] = FORMAT_VERSION
        file.attrs["argument_digest"] = argument_digest
        file.attrs["result_digest"] = self._hasher.hexdigest()

    def _write_node(self, parent: h5py.Group, name: str, value: Any, path: str) -> None:
        tp = type(value)
        if value is None:
            _group(parent, name, "none")
            self._hasher.feed_none()
        elif _SCALAR_TYPES.get(tp.__name__) is tp:
            self._hasher.feed(value, path)
            _write_scalar(parent, name, value)
        elif tp is np.ndarray:
            self._hasher.feed_numpy_array(value, path)
            _write_array(parent, name, value)
        elif is_numpy_scalar(value):
            self._hasher.feed_numpy_scalar(value)
            ds = parent.create_dataset(name, data=value)
            ds.attrs["numpy_scalar_dtype"] = value.dtype.char
        elif _jax.is_array(value):
            self._write_jax(parent, name, value, path)
        elif tp is list or tp is tuple or tp is dict:
            self._write_container(parent, name, value, path)
        else:
            raise ValueTypeError(f"{path}: unsupported value type {tp.__name__}")

    def _write_jax(self, parent: h5py.Group, name: str, value: Any, path: str) -> None:
        data, implementation = _jax.to_host(value, path)
        self._hasher.feed_jax_host(data, implementation)
        ds = parent.create_dataset(name, data=data)
        ds.attrs["jax_kind"] = "prng_key" if implementation is not None else "array"
        if implementation is not None:
            ds.attrs["jax_impl"] = implementation

    def _write_container(
        self, parent: h5py.Group, name: str, value: Any, path: str
    ) -> None:
        identity = id(value)
        if identity in self._ancestors:
            raise ValueTypeError(f"{path}: cycle in runtime value")
        self._ancestors.add(identity)
        kind = type(value).__name__
        group = _group(parent, name, kind)
        if kind == "dict":
            self._write_dict(group, value, path)
        else:
            self._write_sequence(group, kind, value, path)
        self._ancestors.remove(identity)

    def _write_sequence(
        self,
        group: h5py.Group,
        kind: str,
        value: list[Any] | tuple[Any, ...],
        path: str,
    ) -> None:
        if kind == "list":
            self._hasher.feed_list_start(len(value))
        else:
            self._hasher.feed_tuple_start(len(value))
        for i, item in enumerate(value):
            self._write_node(group, str(i), item, f"{path}[{i}]")
        if kind == "list":
            self._hasher.feed_list_end()
        else:
            self._hasher.feed_tuple_end()

    def _write_dict(self, group: h5py.Group, value: dict[str, Any], path: str) -> None:
        self._hasher.feed_dict_start(len(value))
        keys: list[str] = []
        for i, (key, item) in enumerate(value.items()):
            if type(key) is not str:
                raise ValueTypeError(f"{path}.<key>: expected str, got {key!r}")
            self._hasher.feed_str(key, f"{path}.<key>")
            keys.append(key)
            self._write_node(group, str(i), item, f"{path}[{key!r}]")
        self._hasher.feed_dict_end()
        group.attrs["keys"] = json.dumps(keys, allow_nan=False)


class _Reader:
    def __init__(self) -> None:
        self._hasher = Hasher()
        self.has_jax = False

    def read(self, file: h5py.File, path: Path, expected_argument_digest: str) -> Any:
        version = _attr(file, "format_version", path)
        if (
            not isinstance(version, Integral)
            or isinstance(version, bool)
            or int(version) != FORMAT_VERSION
        ):
            raise StorageFormatError(
                f"{path}: unsupported format_version {version!r} "
                f"(expected {FORMAT_VERSION})"
            )
        argument_digest = _require_hex64(
            _attr(file, "argument_digest", path), path, "argument_digest"
        )
        if argument_digest != expected_argument_digest:
            raise DigestMismatchError(
                f"{path}: argument_digest disagrees with requested entry"
            )
        expected_result_digest = _require_hex64(
            _attr(file, "result_digest", path), path, "result_digest"
        )
        if list(file.keys()) != ["result"]:
            raise StorageFormatError(f"{path}: expected single root entry 'result'")
        if not isinstance(file.get("result", getlink=True), h5py.HardLink):
            raise StorageFormatError(f"{path}: root 'result' must be a hard link")
        value = self._read_node(file["result"], "result")
        if self._hasher.hexdigest() != expected_result_digest:
            raise DigestMismatchError(
                f"{path}: result_digest disagrees with stored content"
            )
        return value

    def _read_node(self, obj: Any, where: str) -> Any:
        if isinstance(obj, h5py.Dataset):
            return self._read_dataset(obj, where)
        if not isinstance(obj, h5py.Group):
            raise StorageFormatError(f"{where}: unsupported HDF5 object")
        kind = _attr(obj, "kind", where)
        if kind == "none":
            if len(obj):
                raise StorageFormatError(f"{where}: none has children")
            self._hasher.feed_none()
            return None
        if kind == "scalar":
            if len(obj):
                raise StorageFormatError(f"{where}: scalar has children")
            value = _read_scalar(obj, where)
            self._feed_scalar(value, where)
            return value
        if kind in ("list", "tuple"):
            return self._read_sequence(obj, kind, where)
        if kind == "dict":
            return self._read_dict(obj, where)
        raise StorageFormatError(f"{where}: unknown node kind {kind!r}")

    def _feed_scalar(self, value: Any, where: str) -> None:
        try:
            self._hasher.feed(value, where)
        except ValueTypeError as exc:
            raise StorageFormatError(str(exc)) from exc

    def _read_dataset(self, ds: h5py.Dataset, where: str) -> Any:
        if "jax_kind" in ds.attrs:
            return self._read_jax(ds, where)
        if "jax_impl" in ds.attrs:
            raise StorageFormatError(f"{where}: missing jax_kind attribute")
        if "numpy_scalar_dtype" in ds.attrs:
            code = _attr(ds, "numpy_scalar_dtype", where)
            dtype = numpy_scalar_dtype(code) if isinstance(code, str) else None
            if dtype is None or ds.shape != () or ds.dtype.newbyteorder("=") != dtype:
                raise StorageFormatError(f"{where}: malformed NumPy scalar dataset")
            value = np.asarray(ds[()], dtype=dtype)[()]
            self._hasher.feed_numpy_scalar(value)
            return value
        array = _read_array(ds, where)
        self._hasher.feed_numpy_array(array, where)
        return array

    def _read_jax(self, ds: h5py.Dataset, where: str) -> _jax.HostArray:
        kind = _attr(ds, "jax_kind", where)
        if not isinstance(kind, str) or kind not in ("array", "prng_key"):
            raise StorageFormatError(f"{where}: unsupported jax_kind {kind!r}")
        if kind == "prng_key":
            implementation = _jax.validate_key_implementation(
                _attr(ds, "jax_impl", where), where
            )
        else:
            if "jax_impl" in ds.attrs:
                raise StorageFormatError(
                    f"{where}: unexpected jax_impl on numeric JAX array"
                )
            implementation = None
        if ds.dtype.kind == "O":
            raise StorageFormatError(
                f"{where}: object/variable-length datasets are unsupported"
            )
        if ds.shape is None:
            raise StorageFormatError(f"{where}: invalid JAX shape")
        data = np.asarray(ds[()])
        payload = _jax.HostArray(data, implementation, where)
        self._hasher.feed_jax_host(data, implementation)
        self.has_jax = True
        return payload

    def _read_sequence(
        self, group: h5py.Group, kind: str, where: str
    ) -> list[Any] | tuple[Any, ...]:
        children = _indexed(group, where)
        if kind == "list":
            self._hasher.feed_list_start(len(children))
        else:
            self._hasher.feed_tuple_start(len(children))
        items = [
            self._read_node(child, f"{where}[{i}]") for i, child in enumerate(children)
        ]
        if kind == "list":
            self._hasher.feed_list_end()
            return items
        self._hasher.feed_tuple_end()
        return tuple(items)

    def _read_dict(self, group: h5py.Group, where: str) -> dict[str, Any]:
        children = _indexed(group, where)
        raw_keys = _attr(group, "keys", where)
        if not isinstance(raw_keys, str):
            raise StorageFormatError(f"{where}: malformed dict keys")
        try:
            keys = json.loads(raw_keys)
        except json.JSONDecodeError as exc:
            raise StorageFormatError(f"{where}: malformed dict keys") from exc
        if (
            not isinstance(keys, list)
            or len(keys) != len(children)
            or not all(type(key) is str for key in keys)
            or len(set(keys)) != len(keys)
        ):
            raise StorageFormatError(f"{where}: invalid dict keys")
        self._hasher.feed_dict_start(len(keys))
        result: dict[str, Any] = {}
        for key, child in zip(keys, children, strict=True):
            self._feed_scalar(key, f"{where}.<key>")
            result[key] = self._read_node(child, f"{where}[{key!r}]")
        self._hasher.feed_dict_end()
        return result


def _materialize_jax(value: Any) -> Any:
    if isinstance(value, _jax.HostArray):
        return value.restore()
    tp = type(value)
    if tp is list:
        return [_materialize_jax(item) for item in value]
    if tp is tuple:
        return tuple(_materialize_jax(item) for item in value)
    if tp is dict:
        return {k: _materialize_jax(v) for k, v in value.items()}
    return value


def write_entry(path: Path, result: Any, argument_digest: str) -> None:
    """Write the result and metadata to the supplied file."""
    with h5py.File(path, "w") as file:
        _Writer().write(file, result, argument_digest)


def read_entry(path: Path, expected_argument_digest: str) -> Any:
    """Read, validate, and verify a cached HDF5 entry."""
    try:
        file = h5py.File(path, "r")
    except FileNotFoundError as exc:
        raise CacheFileNotFoundError(f"{path}: no cache entry file") from exc
    except (IsADirectoryError, PermissionError):
        raise
    except OSError as exc:
        raise StorageFormatError(f"{path}: not a readable HDF5 file: {exc}") from exc

    reader = _Reader()
    with file:
        try:
            host_value = reader.read(file, path, expected_argument_digest)
        except StashedError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise StorageFormatError(
                f"{path}: malformed stored structure: {exc}"
            ) from exc

    return _materialize_jax(host_value) if reader.has_jax else host_value
