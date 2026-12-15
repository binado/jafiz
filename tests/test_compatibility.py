"""Check the cache format against a file written by e471b46 before refactoring."""

import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import jafiz

FIXTURE = Path(__file__).parent / "fixtures" / "e471b46.h5"


def spectrum(x: np.ndarray, *, scale: float = 1.0) -> dict[str, Any]:
    return {
        "a/b": [None, True, -1, 1.25, "π"],
        "data": (np.float32(2.5 * scale), x, np.array(["α", "β"])),
    }


def test_existing_entry_and_new_digests(tmp_path: Path) -> None:
    # Use a stable namespace independent of pytest's import mode.
    spectrum.__module__ = "example"
    cached = jafiz.cache(
        spectrum, directory=tmp_path, version="2", backend=jafiz.HDF5Backend()
    )
    x = np.arange(3, dtype=np.int32)
    path = cached.path(x)
    with h5py.File(FIXTURE, "r") as original:
        assert path.stem == original.attrs["argument_digest"]
        path.parent.mkdir(parents=True)
        shutil.copyfile(FIXTURE, path)
        default = jafiz.cache(spectrum, directory=tmp_path, version="2")
        assert default.path(x) == path.with_suffix(".zip")
        assert not default.exists(x)
        default(x)
        default.clear()
        assert path.read_bytes() == FIXTURE.read_bytes()
        result = cached(x)
        assert result["a/b"] == spectrum(x)["a/b"]
        scalar, numbers, letters = result["data"]
        assert type(scalar) is np.float32 and scalar == 2.5
        np.testing.assert_array_equal(numbers, x, strict=True)
        np.testing.assert_array_equal(letters, ["α", "β"])

        cached.refresh(x)
        with h5py.File(path, "r") as rewritten:
            assert dict(rewritten.attrs) == dict(original.attrs)
