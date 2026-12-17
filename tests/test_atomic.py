import os
import stat
from pathlib import Path

import pytest

from stashed._atomic import atomic_write


def test_new_file_uses_creation_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = tmp_path / "reference"
    reference.touch(mode=0o666)
    dest = tmp_path / "entry"

    def reject_umask(mask: int) -> int:
        pytest.fail("atomic_write called os.umask")

    def write(temp: Path) -> None:
        assert stat.S_IMODE(temp.stat().st_mode) == 0o600
        temp.write_text("new")

    monkeypatch.setattr(os, "umask", reject_umask)
    atomic_write(dest, write)

    assert dest.read_text() == "new"
    assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


def test_refresh_preserves_permissions(tmp_path: Path) -> None:
    dest = tmp_path / "entry"
    dest.write_text("old")
    dest.chmod(0o640)

    atomic_write(dest, Path.touch)

    assert dest.read_bytes() == b""
    assert stat.S_IMODE(dest.stat().st_mode) == 0o640


def test_symlink_destination_uses_creation_permissions(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("old")
    target.chmod(0o700)
    dest = tmp_path / "entry"
    dest.symlink_to(target)
    reference = tmp_path / "reference"
    reference.touch(mode=0o666)

    atomic_write(dest, Path.touch)

    assert not dest.is_symlink()
    assert dest.read_bytes() == b""
    assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)
    assert target.read_text() == "old"
    assert stat.S_IMODE(target.stat().st_mode) == 0o700
