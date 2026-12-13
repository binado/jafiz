"""Filesystem operations for cache namespaces and individual entries."""

import re
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _digest, _storage
from ._errors import StorageFormatError
from ._values import validate_result

__all__ = ["CacheNamespace", "CacheEntry", "CacheInfo"]

_ENTRY_FILENAME = re.compile(r"^[0-9a-f]{64}\.h5$")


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
    """A function's versioned directory within a cache root."""

    directory: Path
    name: str
    version: str

    @property
    def _namespace_dir(self) -> Path:
        return self.directory / self.name

    @property
    def _version_dir(self) -> Path:
        return self._namespace_dir / self.version

    def _check_directory_links(self) -> None:
        if self._namespace_dir.is_symlink() or self._version_dir.is_symlink():
            raise StorageFormatError(
                f"{self._version_dir}: refusing to use cache through symbolic link"
            )

    def entry(self, arguments: Mapping[str, Any]) -> "CacheEntry":
        digest = _digest.digest_arguments(
            arguments, namespace=self.name, version=self.version
        )
        return CacheEntry(self, digest)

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
        root = self.directory.resolve()
        resolved = ver_dir.resolve()
        if resolved.parent.parent != root:
            raise StorageFormatError(
                f"{ver_dir}: cache directory escapes root {self.directory}"
            )
        for entry in ver_dir.iterdir():
            if not _ENTRY_FILENAME.fullmatch(entry.name):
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
        return self.namespace._version_dir / f"{self.digest}.h5"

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
                return True, _storage.read_entry(self.path, self.digest)
            except FileNotFoundError:
                pass
        return False, None

    def store(self, result: Any) -> None:
        validate_result(result)
        self.namespace._check_directory_links()
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        _storage.write_entry(path, result, self.digest)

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
