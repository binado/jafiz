"""Single-entry HDF5 storage for cached function results."""

import json
import math
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from . import _jax
from ._atomic import atomic_write
from ._digest import (
    NUMPY_SCALAR_DTYPES,
    NUMPY_SCALAR_TYPES,
    Hasher,
    encode_utf8,
    is_jax_array,
)
from ._errors import DigestMismatchError, StorageFormatError, ThunkError, ValueTypeError

FORMAT_VERSION = 1
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NONFINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


@dataclass(frozen=True, slots=True)
class _JaxHost:
    data: np.ndarray
    kind: str
    implementation: str | None
    path: str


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


# -- scalars -------------------------------------------------------------


def _encode_scalar(value: Any) -> str:
    if type(value) is float and not math.isfinite(value):
        value = (
            "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        )
    return json.dumps(value, allow_nan=False)


def _write_scalar(parent: h5py.Group, name: str, value: Any) -> None:
    g = parent.create_group(name)
    g.attrs["kind"] = "scalar"
    g.attrs["type"] = type(value).__name__
    g.attrs["value"] = _encode_scalar(value)


def _read_scalar(g: h5py.Group, where: str) -> Any:
    type_name = _attr(g, "type", where)
    if not isinstance(type_name, str):
        raise StorageFormatError(f"{where}: malformed scalar type {type_name!r}")
    tp = {"bool": bool, "int": int, "float": float, "str": str}.get(type_name)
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


# -- arrays --------------------------------------------------------------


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


# -- groups & recursive tree ---------------------------------------------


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


def _write_node(
    parent: h5py.Group,
    name: str,
    value: Any,
    path: str,
    hasher: Hasher,
    stack: tuple[int, ...] = (),
) -> None:
    if value is None:
        _group(parent, name, "none")
        hasher.feed_none()
        return
    tp = type(value)
    if tp is bool:
        hasher.feed_bool(value)
        _write_scalar(parent, name, value)
        return
    if tp is int:
        hasher.feed_int(value)
        _write_scalar(parent, name, value)
        return
    if tp is float:
        hasher.feed_float(value)
        _write_scalar(parent, name, value)
        return
    if tp is str:
        hasher.feed_str(value, path)
        _write_scalar(parent, name, value)
        return
    if tp is np.ndarray:
        hasher.feed_numpy_array(value, path)
        _write_array(parent, name, value)
        return
    if tp in NUMPY_SCALAR_TYPES:
        hasher.feed_numpy_scalar(value)
        ds = parent.create_dataset(name, data=value)
        ds.attrs["numpy_scalar_dtype"] = value.dtype.char
        return
    if is_jax_array(value):
        data, implementation = _jax.to_host(value, path)
        hasher.feed_jax_host(data, implementation)
        ds = parent.create_dataset(name, data=data)
        ds.attrs["jax_kind"] = "prng_key" if implementation is not None else "array"
        if implementation is not None:
            ds.attrs["jax_impl"] = implementation
        return
    if tp is list or tp is tuple:
        if id(value) in stack:
            raise ValueTypeError(f"{path}: cycle in runtime value")
        next_stack = (*stack, id(value))
        g = _group(parent, name, tp.__name__)
        if tp is list:
            hasher.feed_list_start(len(value))
        else:
            hasher.feed_tuple_start(len(value))
        for i, item in enumerate(value):
            _write_node(g, str(i), item, f"{path}[{i}]", hasher, next_stack)
        if tp is list:
            hasher.feed_list_end()
        else:
            hasher.feed_tuple_end()
        return
    if tp is dict:
        if id(value) in stack:
            raise ValueTypeError(f"{path}: cycle in runtime value")
        next_stack = (*stack, id(value))
        g = _group(parent, name, "dict")
        hasher.feed_dict_start(len(value))
        keys: list[str] = []
        for i, (k, item) in enumerate(value.items()):
            if type(k) is not str:
                raise ValueTypeError(f"{path}.<key>: expected str, got {k!r}")
            encode_utf8(k, f"{path}.<key>")
            hasher.feed_str(k, f"{path}.<key>")
            keys.append(k)
            _write_node(g, str(i), item, f"{path}[{k!r}]", hasher, next_stack)
        hasher.feed_dict_end()
        g.attrs["keys"] = json.dumps(keys, allow_nan=False)
        return
    raise ValueTypeError(f"{path}: unsupported value type {tp.__name__}")


def _read_node(obj: Any, where: str, hasher: Hasher) -> tuple[Any, bool]:
    if isinstance(obj, h5py.Dataset):
        if "jax_kind" in obj.attrs:
            kind = _attr(obj, "jax_kind", where)
            if not isinstance(kind, str) or kind not in ("array", "prng_key"):
                raise StorageFormatError(f"{where}: unsupported jax_kind {kind!r}")
            if kind == "prng_key":
                impl = _attr(obj, "jax_impl", where)
                if not isinstance(impl, str) or impl not in _jax.KEY_SHAPES:
                    raise StorageFormatError(
                        f"{where}: unsupported PRNG implementation {impl!r}"
                    )
            else:
                if "jax_impl" in obj.attrs:
                    raise StorageFormatError(
                        f"{where}: unexpected jax_impl on numeric JAX array"
                    )
                impl = None
            if obj.dtype.kind == "O":
                raise StorageFormatError(
                    f"{where}: object/variable-length datasets are unsupported"
                )
            if obj.shape is None:
                raise StorageFormatError(f"{where}: invalid JAX shape")
            data = np.asarray(obj[()])
            if impl is not None:
                key_shape = _jax.KEY_SHAPES[impl]
                if (
                    data.dtype != np.dtype("uint32")
                    or data.ndim < len(key_shape)
                    or data.shape[-len(key_shape) :] != key_shape
                ):
                    raise StorageFormatError(
                        f"{where}: malformed PRNG key payload; "
                        f"expected uint32 with trailing shape {key_shape}"
                    )
            elif data.dtype not in _jax.NUMERIC_DTYPES:
                raise StorageFormatError(
                    f"{where}: unsupported JAX payload dtype {data.dtype}"
                )
            hasher.feed_jax_host(data, impl)
            return _JaxHost(data, kind, impl, where), True
        if "jax_impl" in obj.attrs:
            raise StorageFormatError(f"{where}: missing jax_kind attribute")
        if "numpy_scalar_dtype" in obj.attrs:
            code = _attr(obj, "numpy_scalar_dtype", where)
            dtype = NUMPY_SCALAR_DTYPES.get(code) if isinstance(code, str) else None
            if dtype is None or obj.shape != () or obj.dtype.newbyteorder("=") != dtype:
                raise StorageFormatError(f"{where}: malformed NumPy scalar dataset")
            value = np.asarray(obj[()], dtype=dtype)[()]
            hasher.feed_numpy_scalar(value)
            return value, False
        arr = _read_array(obj, where)
        hasher.feed_numpy_array(arr, where)
        return arr, False
    if not isinstance(obj, h5py.Group):
        raise StorageFormatError(f"{where}: unsupported HDF5 object")
    kind = _attr(obj, "kind", where)
    if kind == "none":
        if len(obj):
            raise StorageFormatError(f"{where}: none has children")
        hasher.feed_none()
        return None, False
    if kind == "scalar":
        if len(obj):
            raise StorageFormatError(f"{where}: scalar has children")
        value = _read_scalar(obj, where)
        tp = type(value)
        if tp is bool:
            hasher.feed_bool(value)
        elif tp is int:
            hasher.feed_int(value)
        elif tp is float:
            hasher.feed_float(value)
        else:
            try:
                hasher.feed_str(value, where)
            except ValueTypeError as exc:
                raise StorageFormatError(str(exc)) from exc
        return value, False
    if kind in ("list", "tuple"):
        children = _indexed(obj, where)
        if kind == "list":
            hasher.feed_list_start(len(children))
        else:
            hasher.feed_tuple_start(len(children))
        items: list[Any] = []
        has_jax = False
        for i, child in enumerate(children):
            item, child_jax = _read_node(child, f"{where}[{i}]", hasher)
            items.append(item)
            has_jax = has_jax or child_jax
        if kind == "list":
            hasher.feed_list_end()
            return items, has_jax
        hasher.feed_tuple_end()
        return tuple(items), has_jax
    if kind == "dict":
        children = _indexed(obj, where)
        raw_keys = _attr(obj, "keys", where)
        if not isinstance(raw_keys, str):
            raise StorageFormatError(f"{where}: malformed dict keys")
        try:
            keys = json.loads(raw_keys)
        except json.JSONDecodeError as exc:
            raise StorageFormatError(f"{where}: malformed dict keys") from exc
        if (
            not isinstance(keys, list)
            or len(keys) != len(children)
            or not all(type(k) is str for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise StorageFormatError(f"{where}: invalid dict keys")
        hasher.feed_dict_start(len(keys))
        result: dict[str, Any] = {}
        has_jax = False
        for key, child in zip(keys, children, strict=True):
            try:
                hasher.feed_str(key, f"{where}.<key>")
            except ValueTypeError as exc:
                raise StorageFormatError(str(exc)) from exc
            value, child_jax = _read_node(child, f"{where}[{key!r}]", hasher)
            result[key] = value
            has_jax = has_jax or child_jax
        hasher.feed_dict_end()
        return result, has_jax
    raise StorageFormatError(f"{where}: unknown node kind {kind!r}")


def _materialize_jax(value: Any) -> Any:
    if isinstance(value, _JaxHost):
        return _jax.from_host(value.data, value.kind, value.implementation, value.path)
    tp = type(value)
    if tp is list:
        return [_materialize_jax(item) for item in value]
    if tp is tuple:
        return tuple(_materialize_jax(item) for item in value)
    if tp is dict:
        return {k: _materialize_jax(v) for k, v in value.items()}
    return value


def write_entry(path: Path, result: Any, argument_digest: str) -> None:
    """Write ``result`` and metadata to a temporary HDF5 file, then replace ``path``."""

    def write(temp: Path) -> None:
        hasher = Hasher()
        with h5py.File(temp, "w") as f:
            _write_node(f, "result", result, "result", hasher)
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["argument_digest"] = argument_digest
            f.attrs["result_digest"] = hasher.hexdigest()

    atomic_write(path, write)


def read_entry(path: Path, expected_argument_digest: str) -> Any:
    """Read, validate, and verify a cached HDF5 entry."""
    try:
        f = h5py.File(path, "r")
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise
    except OSError as exc:
        raise StorageFormatError(f"{path}: not a readable HDF5 file: {exc}") from exc

    with f:
        try:
            version = _attr(f, "format_version", path)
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
                _attr(f, "argument_digest", path), path, "argument_digest"
            )
            if argument_digest != expected_argument_digest:
                raise DigestMismatchError(
                    f"{path}: argument_digest disagrees with requested entry"
                )
            expected_result_digest = _require_hex64(
                _attr(f, "result_digest", path), path, "result_digest"
            )
            if list(f.keys()) != ["result"]:
                raise StorageFormatError(f"{path}: expected single root entry 'result'")
            if not isinstance(f.get("result", getlink=True), h5py.HardLink):
                raise StorageFormatError(f"{path}: root 'result' must be a hard link")
            hasher = Hasher()
            host_value, has_jax = _read_node(f["result"], "result", hasher)
            if hasher.hexdigest() != expected_result_digest:
                raise DigestMismatchError(
                    f"{path}: result_digest disagrees with stored content"
                )
        except ThunkError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise StorageFormatError(
                f"{path}: malformed stored structure: {exc}"
            ) from exc

    return _materialize_jax(host_value) if has_jax else host_value
