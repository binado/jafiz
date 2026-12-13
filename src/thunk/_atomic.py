"""Atomic file publication via a temporary file in the destination directory."""

import contextlib
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

type PathLike = str | os.PathLike[str]
type Writer = Callable[[Path], None]


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _new_temp(dest: Path) -> Path:
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    return Path(name)


def _publish(temp: Path, dest: Path) -> None:
    try:
        mode = dest.stat().st_mode & 0o777
    except FileNotFoundError:
        mode = 0o666 & ~_umask()
    os.chmod(temp, mode)
    os.replace(temp, dest)


def atomic_write(path: PathLike, writer: Writer) -> None:
    """Write to a temp file in the destination directory, then atomically replace."""
    dest = Path(path)
    temp = _new_temp(dest)
    try:
        writer(temp)
        _publish(temp, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
