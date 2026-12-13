"""Atomic file publication via a temporary file in the destination directory."""

import contextlib
import os
import secrets
import stat
from collections.abc import Callable
from pathlib import Path

__all__ = ["atomic_write"]

type PathLike = str | os.PathLike[str]
type Writer = Callable[[Path], None]


def _new_temp(dest: Path) -> tuple[Path, int]:
    while True:
        temp = dest.with_name(f".{dest.name}.{secrets.token_hex(8)}.tmp")
        try:
            return temp, os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue


def _publish(temp: Path, dest: Path, mode: int) -> None:
    with contextlib.suppress(FileNotFoundError):
        existing_mode = dest.lstat().st_mode
        if stat.S_ISREG(existing_mode):
            mode = existing_mode & 0o777
    os.chmod(temp, mode)
    os.replace(temp, dest)


def atomic_write(path: PathLike, writer: Writer) -> None:
    """Write to a temp file in the destination directory, then atomically replace."""
    dest = Path(path)
    temp, fd = _new_temp(dest)
    try:
        try:
            # Keep the kernel-filtered mode for publication and write in private.
            mode = os.fstat(fd).st_mode & 0o777
            os.chmod(temp, 0o600)
        finally:
            os.close(fd)
        writer(temp)
        _publish(temp, dest, mode)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
