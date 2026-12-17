import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

import stashed
from stashed import _atomic
from stashed._digest import digest_arguments
from stashed._storage import FORMAT_VERSION, read_entry, write_entry


def same(a: Any, b: Any) -> None:
    assert type(a) is type(b)
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, np.generic):
        assert a.dtype == b.dtype
        np.testing.assert_equal(a, b)
    elif isinstance(a, float) and math.isnan(a):
        assert math.isnan(b)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            same(a[k], b[k])
    else:
        assert a == b


def roundtrip(tmp_path: Path, value: Any) -> Any:
    path = tmp_path / "entry.h5"
    key = digest_arguments({"x": 1})
    write_entry(path, value, key)
    return read_entry(path, key)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        0,
        -42,
        10**30,
        "",
        "NaN",
        "hello\nworld",
        "é日本",
        [],
        (),
        {},
        list(range(25)),
        (1, "a", 2.5, None, True),
        [None, [1, (2, 3)], {"k": ()}],
        {"": 1, "a/b": 2, ".": 3, "..": 4, "%": 5, "k": 6, "z\n": 7, "null\x00key": 8},
        {"z": 1, "a": 2, "m": 3, "b": 4},
        {"nested": {"empty": [], "arr": np.arange(4.0)}},
        {"nested": [np.float32(1.5), np.array(1.5, dtype=np.float32), 1.5]},
    ],
)
def test_roundtrip_nested_values(tmp_path: Path, value: Any) -> None:
    same(roundtrip(tmp_path, value), value)


@pytest.mark.parametrize("x", [math.nan, math.inf, -math.inf, -0.0, 0.0, 1.5, 1e300])
def test_float_scalars(tmp_path: Path, x: float) -> None:
    out = roundtrip(tmp_path, x)
    assert type(out) is float
    assert math.isnan(x) or math.copysign(1, out) == math.copysign(1, x)
    same(out, x)


def test_signed_nan_roundtrip(tmp_path: Path) -> None:
    out = roundtrip(tmp_path, float("-nan"))
    assert type(out) is float and math.isnan(out)


@pytest.mark.parametrize(
    "value",
    [
        np.bool_(True),
        np.int16(-42),
        np.int64(-42),
        np.longlong(-42),
        np.uint64(2**64 - 1),
        np.ulonglong(2**64 - 1),
        np.float16(1.5),
        np.float32(-0.0),
        np.float64(np.nan),
        np.nextafter(np.longdouble(1), np.longdouble(2)),
        np.complex64(-1 + 2j),
        np.clongdouble(-1 + 2j),
    ],
)
def test_numpy_scalars_roundtrip(tmp_path: Path, value: np.generic) -> None:
    same(roundtrip(tmp_path, value), value)


@pytest.mark.parametrize(
    "arr",
    [
        np.arange(6).reshape(2, 3),
        np.array([1.5, np.nan, np.inf, -np.inf, -0.0]),
        np.array([True, False]),
        np.array([1 + 2j]),
        np.array(["ab", "cde", ""]),
        np.array(["ab", "日本", ""], dtype=">U2"),
        np.array([["é", "日本"], ["x", "yz"]]),
        np.array("scalar-str"),
        np.array(b"scalar-bytes"),
        np.array(b"x", dtype="S8"),
        np.array(5.0),
        np.array([b"ab", b"c"]),
        np.zeros((0, 3)),
        np.zeros((2, 0), dtype="U4"),
        np.zeros((0, 3), dtype="S4"),
        np.zeros(0, dtype="U4"),
        np.arange(4, dtype=np.float16),
        np.arange(4, dtype=">i4"),
        np.arange(4, dtype=np.uint8),
        np.arange(12.0).reshape(3, 4)[:, ::2],
    ],
)
def test_numpy_arrays_roundtrip(tmp_path: Path, arr: np.ndarray) -> None:
    out = roundtrip(tmp_path, arr)
    assert type(out) is np.ndarray
    assert out.dtype.kind == arr.dtype.kind
    assert out.shape == arr.shape
    assert out.dtype.itemsize == arr.dtype.itemsize
    np.testing.assert_array_equal(out, arr)


def test_file_layout_and_indexed_dict_children(tmp_path: Path) -> None:
    path = tmp_path / "entry.h5"
    key = digest_arguments({"x": 1})
    write_entry(path, {"a/b": 1, "..": 2, "": 3}, key)
    with h5py.File(path, "r") as f:
        assert f.attrs["format_version"] == FORMAT_VERSION
        assert f.attrs["argument_digest"] == key
        assert isinstance(f.attrs["result_digest"], str)
        assert len(f.attrs["result_digest"]) == 64
        assert list(f.keys()) == ["result"]
        grp = f["result"]
        assert isinstance(grp, h5py.Group)
        assert grp.attrs["kind"] == "dict"
        assert json.loads(grp.attrs["keys"]) == ["a/b", "..", ""]
        assert sorted(grp.keys()) == ["0", "1", "2"]


def _tamper(path: Path, fn: Any) -> None:
    with h5py.File(path, "r+") as f:
        fn(f)


@pytest.mark.parametrize(
    ("value", "tamper"),
    [
        (1, lambda f: f.attrs.__delitem__("format_version")),
        (1, lambda f: f.attrs.__setitem__("format_version", 99)),
        (1, lambda f: f.attrs.__setitem__("format_version", True)),
        (1, lambda f: f.attrs.__setitem__("format_version", "1")),
        (1, lambda f: f.attrs.__delitem__("argument_digest")),
        (1, lambda f: f.attrs.__setitem__("argument_digest", "bad")),
        (1, lambda f: f.attrs.__delitem__("result_digest")),
        (1, lambda f: f.attrs.__setitem__("result_digest", "A" * 64)),
        (1, lambda f: f.create_group("extra")),
        (1, lambda f: f.__delitem__("result")),
        (1, lambda f: f["result"].attrs.__setitem__("kind", "unknown")),
        (1, lambda f: f["result"].create_group("child")),
        (1, lambda f: f["result"].attrs.__setitem__("value", "3.0")),
        (1, lambda f: f["result"].attrs.__setitem__("value", "oops")),
        (1, lambda f: f["result"].attrs.__setitem__("type", "bytes")),
        (None, lambda f: f["result"].create_group("child")),
        ([1, 2, 3], lambda f: f["result"].__delitem__("1")),
        ([1, 2], lambda f: f["result"].move("1", "5")),
        ([1, 2], lambda f: f["result"].move("1", "01")),
        ([1, 2], lambda f: f["result"].move("1", "-1")),
        ({"a": 1}, lambda f: f["result"].attrs.__delitem__("keys")),
        ({"a": 1}, lambda f: f["result"].attrs.__setitem__("keys", "not-json")),
        ({"a": 1}, lambda f: f["result"].attrs.__setitem__("keys", '["a", "b"]')),
        (
            {"a": 1, "b": 2},
            lambda f: f["result"].attrs.__setitem__("keys", '["a", "a"]'),
        ),
        ({"a": 1}, lambda f: f["result"].attrs.__setitem__("keys", "[1]")),
        ({"a": 1}, lambda f: f["result"].attrs.__setitem__("keys", '["\\ud800"]')),
        ("ok", lambda f: f["result"].attrs.__setitem__("value", '"\\ud800"')),
        (
            np.int32(1),
            lambda f: f["result"].attrs.__setitem__("numpy_scalar_dtype", "d"),
        ),
        (
            np.arange(3, dtype=np.int32),
            lambda f: f["result"].attrs.__setitem__("numpy_scalar_dtype", "i"),
        ),
        (
            np.array(["a"], dtype="<U2"),
            lambda f: f["result"].attrs.__setitem__("numpy_dtype", "<i4"),
        ),
        (
            np.zeros(2),
            lambda f: (
                f.__delitem__("result"),
                f.create_dataset("result", dtype="float64"),
            ),
        ),
    ],
)
def test_malformed_entries_rejected(tmp_path: Path, value: Any, tamper: Any) -> None:
    path = tmp_path / "entry.h5"
    key = digest_arguments({"x": 1})
    write_entry(path, value, key)
    _tamper(path, tamper)
    with pytest.raises(stashed.StorageFormatError):
        read_entry(path, key)


def test_old_v02_file_rejected_as_storage_format_error(tmp_path: Path) -> None:
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as f:
        f.attrs["stashed_format"] = "output"
        f.attrs["storage_version"] = 2
        f.attrs["fingerprints"] = "{}"
    with pytest.raises(stashed.StorageFormatError, match="format_version"):
        read_entry(path, digest_arguments({}))


def test_soft_link_rejected(tmp_path: Path) -> None:
    path = tmp_path / "link.h5"
    key = digest_arguments({"x": 1})
    write_entry(path, [1], key)
    with h5py.File(path, "r+") as f:
        del f["result/0"]
        f["result/0"] = h5py.SoftLink("/result")
    with pytest.raises(stashed.StorageFormatError, match="hard link"):
        read_entry(path, key)


def test_swapped_and_corrupted_entries_raise_digest_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "entry.h5"
    key_a = digest_arguments({"x": 1})
    key_b = digest_arguments({"x": 2})
    write_entry(path, np.array([10, 20]), key_a)

    with pytest.raises(stashed.DigestMismatchError, match="argument_digest"):
        read_entry(path, key_b)

    with h5py.File(path, "r+") as f:
        f["result"][0] = 99
    with pytest.raises(stashed.DigestMismatchError, match="result_digest"):
        read_entry(path, key_a)


def test_numpy_scalar_marker_is_verified(tmp_path: Path) -> None:
    path = tmp_path / "entry.h5"
    key = digest_arguments({"x": 1})
    write_entry(path, np.float32(1.5), key)
    with h5py.File(path, "r+") as f:
        scalar = f["result"]
        assert isinstance(scalar, h5py.Dataset)
        assert scalar.shape == ()
        assert scalar.attrs["numpy_scalar_dtype"] == "f"
        del scalar.attrs["numpy_scalar_dtype"]
    with pytest.raises(stashed.DigestMismatchError, match="result_digest"):
        read_entry(path, key)


def test_not_hdf5_and_atomic_write_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "bad.h5"
    bad.write_text("not hdf5")
    with pytest.raises(stashed.StorageFormatError):
        read_entry(bad, digest_arguments({}))

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def compute() -> int:
        return 1

    compute()
    dest = compute.path()
    assert dest.stat().st_mode & 0o044
    before = dest.read_bytes()

    def fail_publish(temp: Path, target: Path, mode: int) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(_atomic, "_publish", fail_publish)
    with pytest.raises(PermissionError):
        compute.refresh()
    assert dest.read_bytes() == before
    assert list(dest.parent.iterdir()) == [dest]
