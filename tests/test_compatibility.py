"""Check the cache format against a file written by e471b46 before refactoring."""

import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import stashed

FIXTURE = Path(__file__).parent / "fixtures" / "e471b46.h5"


def spectrum(x: np.ndarray, *, scale: float = 1.0) -> dict[str, Any]:
    return {
        "a/b": [None, True, -1, 1.25, "π"],
        "data": (np.float32(2.5 * scale), x, np.array(["α", "β"])),
    }


# Digest of the fixture call under the current argument encoding, which no
# longer includes the function namespace or version.
CURRENT_DIGEST = "12119be336b72f407451e08e0a215110a0d9cc0ec2422a84935db6f12f1b8a13"


def test_existing_entry_and_new_digests(tmp_path: Path) -> None:
    # Use a stable namespace independent of pytest's import mode.
    spectrum.__module__ = "example"
    cached = stashed.cache(
        spectrum, directory=tmp_path, version="2", backend=stashed.HDF5Backend()
    )
    x = np.arange(3, dtype=np.int32)
    path = cached.path(x)
    assert path == tmp_path / "2" / f"{CURRENT_DIGEST}.h5"

    with h5py.File(FIXTURE, "r") as original:
        old_digest = original.attrs["argument_digest"]
        original_attrs = dict(original.attrs)

    # The storage format is unchanged: the old file still reads with its digest.
    restored = stashed.HDF5Backend().read_entry(FIXTURE, old_digest)
    assert restored["a/b"] == spectrum(x)["a/b"]
    scalar, numbers, letters = restored["data"]
    assert type(scalar) is np.float32 and scalar == 2.5
    np.testing.assert_array_equal(numbers, x, strict=True)
    np.testing.assert_array_equal(letters, ["α", "β"])

    # Digests changed, so moving the old file into place does not migrate it.
    assert old_digest != CURRENT_DIGEST
    old_path = path.with_name(f"{old_digest}.h5")
    old_path.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE, old_path)
    assert not cached.exists(x)

    default = stashed.cache(spectrum, directory=tmp_path, version="2")
    assert default.path(x) == path.with_suffix(".zip")
    default(x)
    default.clear()
    assert old_path.read_bytes() == FIXTURE.read_bytes()

    cached(x)
    cached.refresh(x)
    with h5py.File(path, "r") as rewritten:
        assert dict(rewritten.attrs) == {
            **original_attrs,
            "argument_digest": CURRENT_DIGEST,
        }
