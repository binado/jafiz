import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import stashed


def test_invalidate_removes_only_the_matching_entry(tmp_path: Path) -> None:
    calls = 0
    cache_dir = tmp_path / "cache"

    @stashed.cache(directory=cache_dir, ignore=("cache_info",))
    def f(self: int, *, invalidate: int = 2, cache_info: object = None) -> int:
        nonlocal calls
        calls += 1
        return self + invalidate

    assert f.invalidate(self=1) is False
    assert not cache_dir.exists()
    assert f(1) == 3
    assert f(2) == 4

    f.path(1).write_text("damaged cache entry")
    assert f.invalidate(self=1, invalidate=2, cache_info=object()) is True
    assert f.invalidate(1) is False
    assert not f.path(1).exists()
    assert f(2) == 4
    assert calls == 2
    assert f(1) == 3
    assert calls == 3


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires FIFO support")
def test_invalidate_rejects_special_files(tmp_path: Path) -> None:
    @stashed.cache(directory=tmp_path)
    def f(x: int) -> int:
        return x

    entry = f.path(1)
    entry.parent.mkdir(parents=True)
    os.mkfifo(entry)

    with pytest.raises(stashed.StorageFormatError, match="regular file"):
        f.invalidate(1)

    assert entry.exists()
    assert f.cache_info() == stashed.CacheInfo(entries=0, size_bytes=0)
    f.clear()
    assert entry.exists()


def test_cache_info_counts_current_version_entry_files(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"

    @stashed.cache(directory=cache_dir)
    def f(x: int) -> int:
        return x + 1

    empty = stashed.CacheInfo(entries=0, size_bytes=0)
    assert f.cache_info() == empty
    assert not cache_dir.exists()

    assert f(1) == 2
    assert f(2) == 3
    other_version = stashed.cache(f.__wrapped__, directory=cache_dir, version="2")
    assert other_version(1) == 2

    @stashed.cache(directory=tmp_path / "other")
    def other_function(x: int) -> int:
        return x

    assert other_function(1) == 1

    version_dir = f.path(1).parent
    (version_dir / "notes.zip").write_bytes(b"unrelated")
    (version_dir / ("0" * 64 + ".zip")).mkdir()
    (version_dir / ("a" * 64 + ".zip")).symlink_to(f.path(1))
    (version_dir / ("b" * 64 + ".zip")).symlink_to(version_dir / "missing")
    f.path(2).write_bytes(b"damaged cache entry")

    info = f.cache_info()
    assert info == stashed.CacheInfo(
        entries=2, size_bytes=f.path(1).stat().st_size + f.path(2).stat().st_size
    )
    with pytest.raises(FrozenInstanceError):
        setattr(info, "entries", 3)

    f.clear()
    assert f.cache_info() == empty
    assert info.entries == 2
    assert other_version.cache_info().entries == 1
    assert other_function.cache_info().entries == 1


def test_management_rejects_symbolic_link_version_directory(tmp_path: Path) -> None:
    @stashed.cache(directory=tmp_path / "cache")
    def f(x: int) -> int:
        return x

    entry = f.path(1)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / entry.name
    target.write_bytes(b"keep")
    entry.parent.parent.mkdir(parents=True)
    entry.parent.symlink_to(outside, target_is_directory=True)

    with pytest.raises(stashed.StorageFormatError, match="symbolic link"):
        f.cache_info()
    with pytest.raises(stashed.StorageFormatError, match="symbolic link"):
        f.invalidate(1)
    assert target.read_bytes() == b"keep"
