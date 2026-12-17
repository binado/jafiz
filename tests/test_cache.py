from __future__ import annotations

import functools
import inspect
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

import stashed
from stashed import _atomic, _digest


@dataclass(frozen=True)
class Config:
    scale: float
    tags: tuple[str, ...]


def test_decorator_forms_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[int] = []

    @stashed.cache
    def bare(x: int) -> int:
        """Bare docstring."""
        calls.append(x)
        return x * 2

    @stashed.cache()
    def empty_parens(x: int) -> int:
        return x * 3

    @stashed.cache(directory="results", version="2", ignore=("verbose",))
    def configured(x: int, *, verbose: bool = False) -> int:
        return x + 1

    def plain(x: int) -> int:
        return x - 1

    wrapped = stashed.cache(plain, directory=tmp_path / "wrapped", version="v1")

    for fn in (bare, empty_parens, configured, wrapped):
        assert isinstance(fn, stashed.CachedFunction)

    assert bare.__name__ == "bare"
    assert bare.__doc__ == "Bare docstring."
    assert bare.__wrapped__ is not bare
    assert wrapped.__wrapped__ is plain
    assert list(inspect.signature(configured).parameters) == ["x", "verbose"]
    assert "bare" in repr(bare)

    assert bare(4) == 8
    assert bare(4) == 8
    assert calls == [4]
    assert bare.path(4).parts[:3] == (
        ".stashed",
        f"{bare.__module__}.{bare.__qualname__}",
        "1",
    )
    assert empty_parens(4) == 12
    assert configured(4, verbose=True) == 5
    assert configured(4, verbose=False) == 5
    assert wrapped(4) == 3
    assert wrapped.path(4).parent == tmp_path / "wrapped" / "v1"

    # Reusable configured decorator with a generator passed to ignore. Default
    # directories keep the two functions apart.
    shared = stashed.cache(version="2", ignore=(k for k in ["debug"]))

    @shared
    def first(x: int, debug: bool = False) -> int:
        return x + 10

    @shared
    def second(x: int, debug: bool = False) -> int:
        return x + 20

    assert first(1, debug=False) == 11
    assert first(1, debug=True) == 11
    assert second(1, debug=False) == 21
    assert second(1, debug=True) == 21


def test_equivalent_calls_ignore_and_variadics(tmp_path: Path) -> None:
    seen: list[tuple[Any, ...]] = []

    @stashed.cache(directory=tmp_path, ignore=("workers", "logger"))
    def compute(
        x: int,
        y: int = 2,
        /,
        z: int = 3,
        *extra: int,
        workers: int = 4,
        logger: object = None,
        **opts: int,
    ) -> tuple[int, tuple[int, ...], dict[str, int]]:
        seen.append((x, y, z, extra, workers, logger, opts))
        return x + y + z, extra, opts

    sentinel = object()
    assert compute(1, 2, 3, workers=8, logger=sentinel) == (6, (), {})
    assert seen[-1][4] == 8
    assert seen[-1][5] is sentinel  # ignored parameter reaches body unchanged

    # Equivalent bindings and different ignored values all hit.
    assert compute(1) == (6, (), {})
    assert compute(1, 2) == (6, (), {})
    assert compute(1, 2, z=3, workers=1, logger=object()) == (6, (), {})
    assert len(seen) == 1

    # Variadic args and kwargs order distinguish entries.
    assert compute(1, 2, 3, 4, 5) == (6, (4, 5), {})
    assert compute(1, 2, 3, a=1, b=2) == (6, (), {"a": 1, "b": 2})
    assert compute(1, 2, 3, b=2, a=1) == (6, (), {"b": 2, "a": 1})
    assert len(seen) == 4

    # Ignoring variadic parameters works as whole parameters.
    vcalls = 0

    @stashed.cache(directory=tmp_path, ignore=("args", "kwargs"))
    def var_ignored(x: int, *args: object, **kwargs: object) -> int:
        nonlocal vcalls
        vcalls += 1
        return x

    assert var_ignored(1, object(), bad=object()) == 1
    assert var_ignored(1, 2, 3, other=4) == 1
    assert vcalls == 1


def test_hit_miss_discrimination_and_array_normalization(tmp_path: Path) -> None:
    calls = 0

    @stashed.cache(directory=tmp_path)
    def run(x: Any, cfg: Any = None) -> int:
        nonlocal calls
        calls += 1
        return calls

    arr = np.arange(6, dtype=np.int32).reshape(2, 3)
    first = run(arr, Config(1.0, ("a",)))
    assert first == 1

    # Equivalent layout and byte order hit.
    assert run(np.asfortranarray(arr), Config(1.0, ("a",))) == 1
    assert run(arr.astype(">i4"), Config(1.0, ("a",))) == 1
    assert calls == 1

    # Changing element, dtype, shape, or dataclass field misses.
    assert run(arr + 1, Config(1.0, ("a",))) == 2
    assert run(arr.astype(np.int64), Config(1.0, ("a",))) == 3
    assert run(arr.reshape(3, 2), Config(1.0, ("a",))) == 4
    assert run(arr, Config(2.0, ("a",))) == 5
    arr[0, 0] = 99
    assert run(arr, Config(1.0, ("a",))) == 6

    # Different version misses; different directory misses.
    same_name_v2 = stashed.cache(run.__wrapped__, directory=tmp_path, version="2")
    assert same_name_v2(arr, Config(1.0, ("a",))) == 7

    @stashed.cache(directory=tmp_path / "other")
    def other(x: Any, cfg: Any = None) -> int:
        return 99

    assert other(arr, Config(1.0, ("a",))) == 99


def test_control_names_do_not_collide_with_wrapped_params(tmp_path: Path) -> None:
    @stashed.cache(directory=tmp_path)
    def tricky(
        self: int,
        directory: str,
        version: str,
        ignore: int,
        refresh: bool,
        exists: bool,
        path: str,
        clear: bool,
        invalidate: bool,
        cache_info: bool,
    ) -> dict[str, Any]:
        return {
            "self": self,
            "directory": directory,
            "version": version,
            "ignore": ignore,
            "refresh": refresh,
            "exists": exists,
            "path": path,
            "clear": clear,
            "invalidate": invalidate,
            "cache_info": cache_info,
        }

    kw = {
        "self": 1,
        "directory": "d",
        "version": "v",
        "ignore": 2,
        "refresh": True,
        "exists": False,
        "path": "p",
        "clear": True,
        "invalidate": True,
        "cache_info": False,
    }
    assert tricky(**kw) == kw
    assert tricky.exists(**kw) is True
    assert tricky.path(**kw).is_file()
    assert tricky.refresh(**kw) == kw
    assert tricky.invalidate(**kw)


def test_numpy_scalar_arguments_and_reduction_results(tmp_path: Path) -> None:
    calls = 0

    @stashed.cache(directory=tmp_path)
    def average(x: np.ndarray, offset: np.float32) -> np.float32:
        nonlocal calls
        calls += 1
        return x.mean() + offset

    x = np.arange(4, dtype=np.float32)
    for _ in range(2):
        result = average(x, np.float32(1))
        assert type(result) is np.float32
        assert result == 2.5
    assert calls == 1


def test_none_is_a_valid_cached_result(tmp_path: Path) -> None:
    calls = 0

    @stashed.cache(directory=tmp_path)
    def side_effect_free(x: int) -> None:
        nonlocal calls
        calls += 1
        return None

    assert side_effect_free(1) is None
    assert side_effect_free(1) is None
    assert calls == 1


def test_invalid_calls_and_unsupported_values(tmp_path: Path) -> None:
    calls = 0

    @stashed.cache(directory=tmp_path, ignore=("required_ignored",))
    def f(x: Any, required_ignored: Any) -> Any:
        nonlocal calls
        calls += 1
        return x

    # Populate entry first.
    assert f(1, "ok") == 1
    assert calls == 1

    # Invalid call fails even when entry exists.
    with pytest.raises(TypeError):
        f(1)  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        f(1, "ok", extra=3)  # ty: ignore[unknown-argument]

    # Unsupported inputs fail before executing the body.
    calls = 0
    with pytest.raises(stashed.ValueTypeError, match=r"x\[0\]:"):
        f([object()], "ok")
    assert calls == 0

    # Unsupported output leaves no entry on disk.
    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def bad_output(kind: str) -> Any:
        if kind == "obj":
            return object()
        if kind == "dc":
            return Config(1.0, ())
        return [1]

    for kind in ("obj", "dc"):
        with pytest.raises(stashed.ValueTypeError, match="result"):
            bad_output(kind)
        assert not bad_output.exists(kind)
        assert not bad_output.path(kind).exists()


def test_path_exists_refresh_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    count = 0

    @stashed.cache(directory=tmp_path, version="1")
    def f(x: int) -> int:
        nonlocal count
        count += 1
        return x * 10 + count

    def no_fs(*args: object, **kwargs: object) -> None:
        raise AssertionError("filesystem touched")

    with monkeypatch.context() as m:
        m.setattr(Path, "stat", no_fs)
        m.setattr(Path, "open", no_fs)
        m.setattr(Path, "mkdir", no_fs)
        p1 = f.path(1)
        p2 = f.path(2)
    assert p1 != p2
    assert count == 0
    assert not tmp_path.exists() or not list(tmp_path.iterdir())

    # exists never creates files and returns False on absent/dir, True on any regular file.
    assert f.exists(1) is False
    assert count == 0
    assert not list(tmp_path.iterdir())

    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text("not even valid hdf5")
    assert f.exists(1) is True  # does not read or validate contents
    p1.unlink()
    p1.mkdir()
    assert f.exists(1) is False
    p1.rmdir()

    # Empty clear is a no-op.
    f.clear()

    # Populate two entries, refresh only one.
    assert f(1) == 11
    assert f(2) == 22
    assert f.refresh(1) == 13
    assert f(1) == 13
    assert f(2) == 22  # sibling untouched by refresh

    # Sibling version, other directory, unrelated files, subdirs, and symlinks survive clear().
    f_v2 = stashed.cache(f.__wrapped__, directory=tmp_path, version="2")
    assert f_v2(1) == 14

    @stashed.cache(directory=tmp_path / "sibling", version="1")
    def sibling(x: int) -> int:
        return x

    assert sibling(1) == 1

    ver_dir = p1.parent
    unrelated_txt = ver_dir / "notes.txt"
    unrelated_zip = ver_dir / "custom.zip"
    subdir = ver_dir / "subdir"
    outside = tmp_path / "outside.zip"
    symlink_entry = ver_dir / ("f" * 64 + ".zip")
    unrelated_txt.write_text("keep")
    unrelated_zip.write_text("keep")
    subdir.mkdir()
    outside.write_text("outside")
    symlink_entry.symlink_to(outside)

    f.clear()
    assert not f.exists(1)
    assert not f.exists(2)
    assert unrelated_txt.is_file()
    assert unrelated_zip.is_file()
    assert subdir.is_dir()
    assert symlink_entry.is_symlink()
    assert outside.is_file()
    assert f_v2.exists(1)
    assert sibling.exists(1)

    # Clearing again when already empty is a no-op.
    f.clear()


def test_clear_refuses_symlinks_escaping_root(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / ("0" * 64 + ".zip")
    victim.write_text("do not delete")

    @stashed.cache(directory=root, version="1")
    def f(x: int) -> int:
        return x

    ver_dir = f.path(1).parent
    ver_dir.parent.mkdir(parents=True)
    ver_dir.symlink_to(outside)

    with pytest.raises(stashed.StorageFormatError, match="symbolic link"):
        f.clear()
    assert victim.is_file()


@pytest.mark.parametrize("link_namespace", [False, True])
def test_cache_refuses_symlinked_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_namespace: bool
) -> None:
    monkeypatch.chdir(tmp_path)

    @stashed.cache
    def f(x: int) -> int:
        return x + 1

    @stashed.cache
    def g(x: int) -> int:
        return x + 2

    assert g(1) == 3
    f_dir = f.path(1).parent
    g_dir = g.path(1).parent
    if link_namespace:
        f_dir.parent.symlink_to(g_dir.parent, target_is_directory=True)
    else:
        f_dir.parent.mkdir()
        f_dir.symlink_to(g_dir, target_is_directory=True)

    for operation in (f, f.refresh, f.exists):
        with pytest.raises(stashed.StorageFormatError, match="symbolic link"):
            operation(1)
    assert g(1) == 3


def test_explicit_directory_may_be_a_symbolic_link(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    link = tmp_path / "results"
    link.symlink_to(scratch, target_is_directory=True)

    @stashed.cache(directory=link)
    def f(x: int) -> int:
        return x + 1

    assert f(1) == 2
    assert f.exists(1)
    assert (scratch / "1" / f.path(1).name).is_file()
    assert f.cache_info().entries == 1
    f.clear()
    assert f.cache_info().entries == 0


def negate(x: int) -> int:
    return -x


def test_entries_copied_between_computations_are_not_detected(
    tmp_path: Path,
) -> None:
    # The call digest no longer covers the directory or version, so an entry
    # copied from another computation with equivalent arguments loads as a hit.
    @stashed.cache(directory=tmp_path / "f")
    def f(x: int) -> int:
        return x + 1

    @stashed.cache(directory=tmp_path / "g")
    def g(x: int) -> int:
        return x * 10

    f_v2 = stashed.cache(negate, directory=tmp_path / "f", version="2")
    assert f(2) == 3
    for other, expected in ((g, 20), (f_v2, -2)):
        other(2)
        assert other.path(2).name == f.path(2).name
        shutil.copyfile(other.path(2), f.path(2))
        assert f(2) == expected


def test_moving_function_keeps_explicit_directory_entries(tmp_path: Path) -> None:
    directory = tmp_path / "results" / "simulation"

    def simulate(x: int, scale: int = 2) -> int:
        return x * scale

    simulate.__module__ = "foo"
    original = stashed.cache(simulate, directory=directory, version="1")
    assert original(3) == 6

    def moved(x: int, scale: int = 2) -> int:
        raise AssertionError("body should not execute on cache hit")

    moved.__module__ = "bar"
    moved.__qualname__ = "simulate"
    relocated = stashed.cache(moved, directory=directory, version="1")

    assert relocated.path(3, scale=2) == original.path(3)
    assert relocated.path(3).parent == directory / "1"
    assert relocated.exists(3)
    assert relocated(3) == 6


def test_version_changes_directory_but_not_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def simulate(x: int) -> int:
        calls.append("run")
        return x

    v1 = stashed.cache(simulate, directory=tmp_path, version="1")
    v2 = stashed.cache(simulate, directory=tmp_path, version="2")
    assert v1(1) == 1
    assert v1.path(1).name == v2.path(1).name
    assert v1.path(1).parent != v2.path(1).parent
    assert not v2.exists(1)
    assert v2(1) == 1
    assert calls == ["run", "run"]

    # Default directories still isolate unrelated functions with equal digests.
    monkeypatch.chdir(tmp_path)

    @stashed.cache
    def first(x: int) -> int:
        return x + 1

    @stashed.cache
    def second(x: int) -> int:
        return x + 2

    assert first(1) == 2
    assert second(1) == 3
    assert first.path(1).name == second.path(1).name
    assert first.path(1).parent.parent == Path(
        ".stashed", f"{first.__module__}.{first.__qualname__}"
    )


@pytest.mark.parametrize("dangling", [False, True])
def test_entry_symlinks_are_never_followed(tmp_path: Path, dangling: bool) -> None:
    calls = 0

    @stashed.cache(directory=tmp_path)
    def f(x: int) -> int:
        nonlocal calls
        calls += 1
        return x

    entry = f.path(1)
    target = tmp_path / "target.zip"
    f(1)
    entry.rename(target)
    if dangling:
        target.unlink()
    entry.symlink_to(target)

    for operation in (f, f.refresh, f.exists, f.invalidate):
        with pytest.raises(stashed.StorageFormatError, match="symbolic link"):
            operation(1)
    assert calls == 1
    assert entry.is_symlink()
    assert target.exists() is not dangling


def test_failures_preserve_existing_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mode = "ok"

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def f(x: int) -> Any:
        if mode == "raise":
            raise RuntimeError("boom")
        if mode == "bad":
            return object()
        return x + 1

    assert f(1) == 2
    path = f.path(1)
    original = path.read_bytes()

    for next_mode, err in [("raise", RuntimeError), ("bad", stashed.ValueTypeError)]:
        mode = next_mode
        with pytest.raises(err):
            f.refresh(1)
        assert path.read_bytes() == original
        assert list(path.parent.iterdir()) == [path]

    mode = "ok"

    def fail_publish(temp: Path, dest: Path, mode: int) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(_atomic, "_publish", fail_publish)
    with pytest.raises(PermissionError):
        f.refresh(1)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]

    monkeypatch.undo()

    def fail_write(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("write failed")

    monkeypatch.setattr(h5py.Group, "create_group", fail_write)
    with pytest.raises(RuntimeError, match="write failed"):
        f.refresh(1)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


def test_corruption_swapped_files_and_os_errors_do_not_recompute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def f(x: int) -> int:
        nonlocal calls
        calls += 1
        return x * 10

    assert f(1) == 10
    assert f(2) == 20
    assert calls == 2

    p1 = f.path(1)
    p2 = f.path(2)
    good1 = p1.read_bytes()

    # Swapped file -> DigestMismatchError.
    shutil.copyfile(p2, p1)
    with pytest.raises(stashed.DigestMismatchError):
        f(1)

    # Corrupted payload -> DigestMismatchError.
    p1.write_bytes(good1)
    with h5py.File(p1, "r+") as h:
        h["result"].attrs["value"] = "999"
    with pytest.raises(stashed.DigestMismatchError):
        f(1)

    # Unknown format version -> StorageFormatError.
    p1.write_bytes(good1)
    with h5py.File(p1, "r+") as h:
        h.attrs["format_version"] = 99
    with pytest.raises(stashed.StorageFormatError):
        f(1)

    # Non-HDF5 bytes -> StorageFormatError.
    p1.write_text("garbage")
    with pytest.raises(stashed.StorageFormatError):
        f(1)

    # Directory at entry path -> IsADirectoryError.
    p1.unlink()
    p1.mkdir()
    with pytest.raises(IsADirectoryError):
        f(1)
    p1.rmdir()

    # Non-regular file (FIFO) -> StorageFormatError.
    if hasattr(os, "mkfifo"):
        os.mkfifo(p1)
        with pytest.raises(stashed.StorageFormatError, match="regular file"):
            f(1)
        p1.unlink()

    # PermissionError on stat propagates.
    def denied(self: Path, **kwargs: object) -> object:
        raise PermissionError("denied")

    with monkeypatch.context() as m:
        m.setattr(Path, "stat", denied)
        with pytest.raises(PermissionError):
            f(1)

    # PermissionError on open propagates (not swallowed into StorageFormatError).
    p1.write_bytes(good1)

    def denied_open(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("unreadable")

    with monkeypatch.context() as m:
        m.setattr(h5py, "File", denied_open)
        with pytest.raises(PermissionError):
            f(1)

    assert calls == 2  # none of the error cases triggered recomputation


def test_digest_computed_once_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @stashed.cache(backend=stashed.HDF5Backend(), directory=tmp_path)
    def mutates(x: np.ndarray) -> int:
        x[0] = 99
        return 1

    x = np.array([1, 2])
    expected_path = mutates.path(x)
    original = _digest.digest_arguments
    count = 0

    def counted(args: Any, **kwargs: str) -> str:
        nonlocal count
        count += 1
        return original(args, **kwargs)

    monkeypatch.setattr(_digest, "digest_arguments", counted)
    assert mutates(x) == 1
    assert count == 1
    assert expected_path.is_file()
    with h5py.File(expected_path, "r") as h:
        assert h.attrs["argument_digest"] == expected_path.stem


@pytest.mark.parametrize(
    "future_import",
    [
        "from __future__ import annotations\n",
        pytest.param(
            "",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 14),
                reason="annotations are evaluated at function definition before Python 3.14",
            ),
        ),
    ],
)
def test_unresolved_annotations_are_never_evaluated(
    tmp_path: Path, future_import: str
) -> None:
    ns: dict[str, Any] = {"__name__": __name__}
    source = (
        f"{future_import}def f(x: NonExistent, y: AlsoMissing = 2) -> Missing:\n"
        "    return x + y\n"
    )
    exec(compile(source, "<test annotations>", "exec", dont_inherit=True), ns)
    cached = stashed.cache(ns["f"], directory=tmp_path)
    assert cached(3) == 5
    assert cached(3) == 5


def test_decoration_validation_errors(tmp_path: Path) -> None:
    async def async_fn(x: int) -> int:
        return x

    def gen_fn(x: int):
        yield x

    async def async_gen_fn(x: int):
        yield x

    class Box:
        def method(self, x: int) -> int:
            return x

        def __call__(self, x: int) -> int:
            return x

    def sync_fn(x: int) -> int:
        return x

    wrapped_async = functools.wraps(async_fn)(lambda x: x)
    already = stashed.cache(sync_fn, directory=tmp_path)

    for bad_target in [
        123,
        Box,
        Box(),
        Box().method,
        functools.partial(sync_fn, 1),
        len,
        already,
        async_fn,
        gen_fn,
        async_gen_fn,
        wrapped_async,
    ]:
        with pytest.raises(TypeError):
            stashed.cache(bad_target, directory=tmp_path)  # ty: ignore[no-matching-overload]

    with pytest.raises(ValueError, match="lambda"):
        stashed.cache(lambda x: x, directory=tmp_path)

    for bad_ver in [
        "",
        ".",
        "..",
        "../x",
        "a/b",
        "a\\b",
        ".hidden",
        "-1",
        "v 1",
        "a:b",
    ]:
        with pytest.raises(ValueError, match="version"):
            stashed.cache(sync_fn, directory=tmp_path, version=bad_ver)

    for bad_ver_type in [1, True, None]:
        with pytest.raises(TypeError, match="version"):
            stashed.cache(sync_fn, directory=tmp_path, version=bad_ver_type)  # ty: ignore[no-matching-overload]

    with pytest.raises(TypeError, match="ignore"):
        stashed.cache(sync_fn, directory=tmp_path, ignore="x")
    with pytest.raises(TypeError, match="ignore"):
        stashed.cache(sync_fn, directory=tmp_path, ignore=[1])  # ty: ignore[no-matching-overload]
    with pytest.raises(ValueError, match="missing"):
        stashed.cache(sync_fn, directory=tmp_path, ignore=("missing",))

    for bad_dir in ["", "bad\x00dir"]:
        with pytest.raises(ValueError, match="directory"):
            stashed.cache(sync_fn, directory=bad_dir)
    with pytest.raises(TypeError, match="directory"):
        stashed.cache(sync_fn, directory=123)  # ty: ignore[no-matching-overload]

    def tampered(x: int) -> int:
        return x

    tampered.__qualname__ = "../escape"
    with pytest.raises(ValueError, match="__qualname__"):
        stashed.cache(tampered, directory=tmp_path)

    def tampered_mod(x: int) -> int:
        return x

    tampered_mod.__module__ = "../escape"
    with pytest.raises(ValueError, match="__module__"):
        stashed.cache(tampered_mod, directory=tmp_path)
