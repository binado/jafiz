"""Filesystem operations for cache namespaces and individual entries."""

import re
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import _digest
from ._atomic import atomic_write
from ._backend import Backend
from ._errors import CacheFileNotFoundError, StorageFormatError

__all__ = ["CacheNamespace", "CacheEntry", "CacheInfo"]


@dataclass(frozen=True, slots=True)
class CacheInfo:
    """On-disk entry count and total file size for one cache version.

    Attributes
    ----------
    entries : int
        Number of regular entry files.
    size_bytes : int
        Sum of the entry file sizes in bytes.
    """

    entries: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class CacheNamespace:
    """The versioned entries of one computation.

    Entries live under ``<root>/<version>`` when ``name`` is ``None`` (an
    explicit directory) and under ``<root>/<name>/<version>`` otherwise (the
    default directory, namespaced by ``<module>.<qualname>``).
    """

    root: Path
    version: str
    backend: Backend
    name: str | None = None
    suffix: str = field(init=False)

    def __post_init__(self) -> None:
        backend = self.backend
        if isinstance(backend, type) or not all(
            callable(getattr(backend, name, None))
            for name in ("validate_result", "write_entry", "read_entry")
        ):
            raise TypeError(
                "backend must be an instance implementing stashed.Backend, "
                f"got {backend!r}"
            )
        suffix = backend.suffix
        if not isinstance(suffix, str):
            raise TypeError(f"backend suffix must be a str, got {suffix!r}")
        if not re.fullmatch(r"\.[A-Za-z0-9][A-Za-z0-9._-]*", suffix):
            raise ValueError(f"invalid backend suffix: {suffix!r}")
        object.__setattr__(self, "suffix", suffix)

    @property
    def directory(self) -> Path:
        """Directory holding every version of this computation."""
        return self.root if self.name is None else self.root / self.name

    @property
    def _version_dir(self) -> Path:
        return self.directory / self.version

    def _check_directory_links(self) -> None:
        # A directory the user supplied may be a symbolic link. Directories
        # stashed creates below it may not.
        managed = [self._version_dir]
        if self.name is not None:
            managed.append(self.directory)
        if any(path.is_symlink() for path in managed):
            raise StorageFormatError(
                f"{self._version_dir}: refusing to use cache through symbolic link"
            )

    def entry(self, arguments: Mapping[str, Any]) -> "CacheEntry":
        return CacheEntry(self, _digest.digest_arguments(arguments))

    def info(self) -> CacheInfo:
        entries = 0
        size_bytes = 0
        for _, size in self._iter_entries():
            entries += 1
            size_bytes += size
        return CacheInfo(entries, size_bytes)

    def clear(self) -> None:
        for entry, _ in self._iter_entries():
            entry.unlink(missing_ok=True)

    def _iter_entries(self) -> Iterator[tuple[Path, int]]:
        self._check_directory_links()
        ver_dir = self._version_dir
        if not ver_dir.exists():
            return
        if not ver_dir.is_dir():
            raise StorageFormatError(
                f"{ver_dir}: cache version path is not a directory"
            )
        if ver_dir.resolve().parent != self.directory.resolve():
            raise StorageFormatError(
                f"{ver_dir}: cache directory escapes root {self.directory}"
            )
        filename = re.compile(r"[0-9a-f]{64}" + re.escape(self.suffix))
        for entry in ver_dir.iterdir():
            if not filename.fullmatch(entry.name):
                continue
            try:
                st = entry.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                yield entry, st.st_size


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """An individual file addressed by its argument digest."""

    namespace: CacheNamespace
    digest: str

    @property
    def path(self) -> Path:
        return self.namespace._version_dir / f"{self.digest}{self.namespace.suffix}"

    def check(self) -> bool:
        """Check path safety and report whether the regular entry exists."""
        self.namespace._check_directory_links()
        path = self.path
        try:
            st = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(st.st_mode):
            raise StorageFormatError(
                f"{path}: refusing to use cache entry symbolic link"
            )
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(path)
        if not stat.S_ISREG(st.st_mode):
            raise StorageFormatError(f"{path}: cache entry is not a regular file")
        return True

    def load(self) -> tuple[bool, Any]:
        """Return the hit status and the restored value, which may be None."""
        if self.check():
            try:
                return True, self.namespace.backend.read_entry(self.path, self.digest)
            except CacheFileNotFoundError:
                pass
        return False, None

    def store(self, result: Any) -> None:
        backend = self.namespace.backend
        backend.validate_result(result)
        self.namespace._check_directory_links()
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, lambda temp: backend.write_entry(temp, result, self.digest))

    def exists(self) -> bool:
        try:
            return self.check()
        except (IsADirectoryError, NotADirectoryError):
            return False

    def invalidate(self) -> bool:
        if not self.check():
            return False
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        return True
