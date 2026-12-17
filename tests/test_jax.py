from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from test_fresh_process import run_fresh

import stashed
from stashed import _jax
from stashed._digest import digest_arguments, digest_value
from stashed._storage import read_entry, write_entry
from stashed._values import validate_result

if TYPE_CHECKING:
    import jax
else:
    jax = pytest.importorskip("jax")


@dataclass
class MixedInput:
    numpy: np.ndarray
    arrays: dict[str, list[jax.Array | None]]
    keys: tuple[jax.Array, ...]


def assert_array(actual: Any, expected: Any) -> None:
    assert isinstance(actual, jax.Array)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
        assert jax.random.key_impl(actual) == jax.random.key_impl(expected)
        np.testing.assert_array_equal(
            jax.random.key_data(actual), jax.random.key_data(expected)
        )
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", sorted(_jax._NUMERIC_DTYPES, key=str))
@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (2, 3)])
def test_numeric_roundtrip(
    tmp_path: Path, dtype: np.dtype, shape: tuple[int, ...]
) -> None:
    with jax.enable_x64():
        raw = np.arange(np.prod(shape), dtype=np.int64).reshape(shape).astype(dtype)
        if dtype.kind == "c":
            raw += (raw * 2j).astype(dtype)
        x = jax.device_put(raw)
        calls = 0

        @stashed.cache(directory=tmp_path)
        def identity(a: jax.Array, n: int = 1) -> jax.Array:
            nonlocal calls
            calls += 1
            return a

        first = identity(x)
        second = identity(x)
        assert calls == 1
        assert_array(first, x)
        assert_array(second, x)
        assert not second.weak_type


@pytest.mark.parametrize(
    "dtype", ["float16", "float32", "float64", "complex64", "complex128"]
)
def test_nonfinite(tmp_path: Path, dtype: str) -> None:
    with jax.enable_x64():
        x = jax.numpy.asarray([np.nan, np.inf, -np.inf, -0.0], dtype=dtype)

        @stashed.cache(directory=tmp_path)
        def identity(a: jax.Array) -> jax.Array:
            return a

        identity(x)
        assert_array(identity(x), x)


@pytest.mark.parametrize("implementation", list(_jax._KEY_SHAPES))
@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (0,), (2, 0)])
def test_key_roundtrip(
    tmp_path: Path, implementation: str, shape: tuple[int, ...]
) -> None:
    key = jax.random.key(17, impl=implementation)
    x = jax.random.split(key, shape) if shape else key
    calls = 0

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def keep_key(k: jax.Array) -> jax.Array:
        nonlocal calls
        calls += 1
        return k

    keep_key(x)
    default = "rbg" if implementation != "rbg" else "threefry2x32"
    with jax.default_prng_impl(default):
        restored = keep_key(x)
    assert calls == 1
    assert_array(restored, x)
    for original, loaded in zip(x.reshape(-1), restored.reshape(-1), strict=True):
        np.testing.assert_array_equal(
            jax.random.normal(original, (5,)), jax.random.normal(loaded, (5,))
        )
    assert digest_value(x) == digest_value(restored)
    with h5py.File(keep_key.path(x), "r") as f:
        ds = f["result"]
        assert isinstance(ds, h5py.Dataset)
        assert ds.attrs["jax_kind"] == "prng_key"
        assert ds.attrs["jax_impl"] == implementation
        assert ds.dtype == np.dtype("uint32")


def test_nested_jax_inputs_outputs_and_no_redundant_hit_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = MixedInput(
        np.arange(3),
        {"a/b": [jax.numpy.ones(2, dtype=jax.numpy.float32), None]},
        (jax.random.key(3),),
    )
    out_value = (
        np.arange(3),
        {"a/b": [jax.numpy.ones(2, dtype=jax.numpy.float32), None]},
        (jax.random.key(3),),
        None,
    )
    calls = 0

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def run(x: MixedInput) -> Any:
        nonlocal calls
        calls += 1
        return out_value

    run(inp)
    loaded = run(inp)
    assert calls == 1
    np.testing.assert_array_equal(loaded[0], out_value[0])
    assert_array(loaded[1]["a/b"][0], out_value[1]["a/b"][0])
    assert loaded[1]["a/b"][1] is None and loaded[3] is None
    assert_array(loaded[2][0], out_value[2][0])

    # Reading a cached JAX entry verifies result_digest on host without device_get.
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unexpected device_get on read")

    entry_path = run.path(inp)
    key = entry_path.stem
    with monkeypatch.context() as m:
        m.setattr(jax, "device_get", forbidden)
        validate_result(out_value)
        loaded_direct = read_entry(entry_path, key)
    assert_array(loaded_direct[2][0], out_value[2][0])


def test_jit_wrapped_function_caching(tmp_path: Path) -> None:
    calls = 0

    def sim(x: jax.Array, scale: float = 2.0) -> jax.Array:
        nonlocal calls
        calls += 1
        return x * scale

    cached = stashed.cache(jax.jit(sim), directory=tmp_path)
    x = jax.numpy.arange(4, dtype=jax.numpy.float32)
    assert_array(cached(x), x * 2.0)
    assert_array(cached(x), x * 2.0)
    assert calls == 1


@pytest.mark.parametrize(
    "kind",
    [
        "weak",
        "deleted",
        "bfloat16",
        "float8_e4m3fn",
        "tracer",
        "nonaddressable",
    ],
)
def test_invalid_arrays_rejected_and_preserve_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bad_out: list[Any] = []

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def accept_input(x: jax.Array) -> jax.Array:
        return x

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def produce_output(seed: int) -> jax.Array:
        if bad_out:
            return bad_out[0]
        return jax.numpy.ones(2, dtype=jax.numpy.float32)

    good = jax.numpy.ones(2, dtype=jax.numpy.float32)
    produce_output(1)
    entry = produce_output.path(1)
    before = entry.read_bytes()

    if kind == "weak":
        x, message = jax.numpy.asarray(1), "weakly typed.*explicit dtype"
    elif kind == "deleted":
        x = jax.numpy.ones(2, dtype=jax.numpy.float32)
        x.delete()
        message = "deleted.*live array"
    elif kind == "tracer":

        def tracing(val: jax.Array) -> jax.Array:
            accept_input(val)
            return val

        with pytest.raises(stashed.ValueTypeError, match="x:.*tracers.*outside"):
            jax.jit(tracing)(good)
        assert entry.read_bytes() == before
        return
    elif kind == "nonaddressable":
        x, message = (
            jax.numpy.ones(2, dtype=jax.numpy.float32),
            "not fully addressable.*gather",
        )
        monkeypatch.setattr(
            type(x), "is_fully_addressable", property(lambda self: False)
        )
    else:
        x, message = jax.numpy.ones(2, dtype=kind), "unsupported JAX dtype.*cast"

    # Invalid input fails before execution.
    with pytest.raises(stashed.ValueTypeError, match=f"x:.*{message}"):
        accept_input(x)

    # Invalid output on refresh preserves existing entry and leaves no temps.
    bad_out.append(x)
    with pytest.raises(stashed.ValueTypeError, match=f"result:.*{message}"):
        produce_output.refresh(1)
    assert entry.read_bytes() == before
    assert list(entry.parent.iterdir()) == [entry]


def test_nested_jax_error_path(tmp_path: Path) -> None:
    @stashed.cache(directory=tmp_path)
    def f(x: Any) -> int:
        raise AssertionError("body must not run")

    value = (MixedInput(np.ones(2), {"bad": [jax.numpy.asarray(1)]}, ()), None)
    with pytest.raises(
        stashed.ValueTypeError, match=r"x\[0\]\.arrays\['bad'\]\[0\]:.*weakly"
    ):
        f(value)


def test_legacy_key_and_digest_tags(tmp_path: Path) -> None:
    x = jax.random.PRNGKey(0)

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def identity(k: jax.Array) -> jax.Array:
        return k

    identity(x)
    assert_array(identity(x), x)
    with h5py.File(identity.path(x), "r") as f:
        assert f["result"].attrs["jax_kind"] == "array"

    digests = [
        digest_value(np.asarray(x)),
        digest_value(x),
        digest_value(jax.random.key(0)),
    ]
    assert len(set(digests)) == 3
    # Same bits and shape, different RNG algorithm.
    assert digest_value(jax.random.key(0, impl="rbg")) != digest_value(
        jax.random.key(0, impl="unsafe_rbg")
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_kind",
        "bad_kind",
        "array_kind",
        "missing_impl",
        "unknown_impl",
        "array_impl",
        "stray_impl",
        "dtype",
        "shape",
        "scalar",
        "group",
        "null",
        "numeric_string",
    ],
)
def test_malformed_jax_storage(tmp_path: Path, corruption: str) -> None:
    path = tmp_path / "entry.h5"
    key = digest_arguments({"x": 1})
    write_entry(path, jax.random.key(1), key)
    with h5py.File(path, "r+") as f:
        ds = f["result"]
        if corruption == "missing_kind":
            del ds.attrs["jax_kind"]
        elif corruption in ("bad_kind", "array_kind"):
            ds.attrs["jax_kind"] = (
                "bogus" if corruption == "bad_kind" else ["array", "prng_key"]
            )
        elif corruption == "missing_impl":
            del ds.attrs["jax_impl"]
        elif corruption in ("unknown_impl", "array_impl"):
            ds.attrs["jax_impl"] = (
                "custom" if corruption == "unknown_impl" else ["rbg", "unsafe_rbg"]
            )
        elif corruption == "stray_impl":
            ds.attrs["jax_kind"] = "array"
        else:
            del f["result"]
            if corruption == "group":
                f.create_group("result")
            else:
                if corruption == "null":
                    ds = f.create_dataset("result", dtype="uint32")
                else:
                    raw = {
                        "dtype": np.ones(2, dtype="float32"),
                        "shape": np.ones(3, dtype="uint32"),
                        "scalar": np.array(1, dtype="uint32"),
                        "numeric_string": np.array([b"a"]),
                    }[corruption]
                    ds = f.create_dataset("result", data=raw)
                ds.attrs["jax_kind"] = (
                    "array" if corruption == "numeric_string" else "prng_key"
                )
                if corruption != "numeric_string":
                    ds.attrs["jax_impl"] = "threefry2x32"
    with pytest.raises(stashed.StorageFormatError, match="result:"):
        read_entry(path, key)


def test_x64_fresh_processes(tmp_path: Path) -> None:
    run_fresh(f"""
        import jax
        import numpy as np
        import stashed

        jax.config.update("jax_enable_x64", True)

        @stashed.cache(backend=stashed.HDF5Backend(), directory={str(tmp_path)!r})
        def make(dtype_name: str) -> jax.Array:
            return jax.numpy.asarray([2**40], dtype=dtype_name)

        for dtype in ["int64", "uint64", "float64", "complex128"]:
            x = make(dtype)
            y = make(dtype)
            assert y.dtype == x.dtype
            np.testing.assert_array_equal(x, y)
    """)
    run_fresh(f"""
        import jax
        import stashed

        jax.config.update("jax_enable_x64", False)

        @stashed.cache(backend=stashed.HDF5Backend(), directory={str(tmp_path)!r})
        def make(dtype_name: str) -> jax.Array:
            raise AssertionError("body must not run")

        for dtype in ["int64", "uint64", "float64", "complex128"]:
            try:
                make(dtype)
            except stashed.ValueTypeError as exc:
                assert "JAX_ENABLE_X64" in str(exc)
            else:
                raise AssertionError("silently narrowed " + dtype)
    """)


def test_importing_jax_after_numpy_cache(tmp_path: Path) -> None:
    run_fresh(f"""
        import sys
        import numpy as np
        import stashed

        @stashed.cache(directory={str(tmp_path)!r})
        def numpy_only(x: np.ndarray) -> np.ndarray:
            return x + 1

        np.testing.assert_array_equal(numpy_only(np.ones(2)), np.full(2, 2.0))
        assert "jax" not in sys.modules

        import jax

        @stashed.cache(directory={str(tmp_path)!r})
        def jax_only(x: jax.Array) -> jax.Array:
            return x + 1

        x = jax.numpy.ones(2, dtype=jax.numpy.float32)
        np.testing.assert_array_equal(jax_only(x), jax_only(x))
    """)


@pytest.mark.parametrize("name", ["custom_test", "threefry2x32"])
def test_custom_prng_rejected(tmp_path: Path, name: str) -> None:
    from jax.extend.random import define_prng_impl

    def unused(*args: Any) -> Any:
        raise AssertionError("custom RNG executed")

    implementation = define_prng_impl(
        key_shape=(2,),
        seed=unused,
        split=unused,
        random_bits=unused,
        fold_in=unused,
        name=name,
        tag="test",
    )
    key = jax.random.wrap_key_data(
        jax.numpy.zeros(2, dtype="uint32"), impl=implementation
    )

    @stashed.cache(directory=tmp_path)
    def f(x: jax.Array) -> jax.Array:
        raise AssertionError("body must not run")

    with pytest.raises(
        stashed.ValueTypeError, match="x: unsupported PRNG implementation"
    ):
        f(key)


def test_failed_host_transfer_preserves_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def make(n: int) -> jax.Array:
        return jax.numpy.ones(n, dtype=jax.numpy.float32)

    make(2)
    entry = make.path(2)
    before = entry.read_bytes()

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(jax, "device_get", fail)
    with pytest.raises(RuntimeError, match="transfer failed"):
        make.refresh(2)
    assert entry.read_bytes() == before
    assert list(entry.parent.iterdir()) == [entry]


def test_pickle_zip_restores_jax_in_fresh_process(tmp_path: Path) -> None:
    @stashed.cache(directory=tmp_path, backend=stashed.PickleZipBackend())
    def simulate() -> tuple[jax.Array, jax.Array]:
        return jax.numpy.arange(4), jax.random.key(77)

    simulate()
    run_fresh(f"""
        import jax
        import numpy as np
        import stashed

        from pathlib import Path

        backend = stashed.PickleZipBackend()
        path = Path({str(simulate.path())!r})
        values, key = backend.read_entry(path, path.stem)
        assert isinstance(values, jax.Array)
        np.testing.assert_array_equal(values, np.arange(4))
        np.testing.assert_array_equal(
            jax.random.key_data(key), jax.random.key_data(jax.random.key(77))
        )
    """)
