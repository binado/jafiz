import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
from helper_funcs import Population, spectra

import stashed

TESTS = Path(__file__).parent


def run_fresh(code: str, *, env: dict[str, str] | None = None) -> str:
    merged = {**os.environ, "PYTHONPATH": str(TESTS)}
    if env:
        merged.update(env)
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=merged,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_numpy_usage_does_not_import_jax(tmp_path: Path) -> None:
    run_fresh(f"""
        import importlib.abc
        import sys

        class NoJax(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "jax" or fullname.startswith("jax."):
                    raise AssertionError("stashed imported JAX")

        sys.meta_path.insert(0, NoJax())
        import numpy as np
        import stashed

        @stashed.cache(directory={str(tmp_path)!r})
        def scale(x: np.ndarray, factor: int = 2) -> np.ndarray:
            return x * factor

        x = np.arange(5, dtype=np.float64)
        np.testing.assert_array_equal(scale(x), x * 2)
        np.testing.assert_array_equal(scale(x), x * 2)
        assert "jax" not in sys.modules
    """)


def test_notebook_restart_across_hash_seeds(tmp_path: Path) -> None:
    first = run_fresh(
        f"""
        import os
        import numpy as np
        import stashed

        os.chdir({str(tmp_path)!r})

        @stashed.cache
        def mean_spectrum(signal, *, window=1024):
            frames = signal.reshape(-1, window)
            power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
            return np.fft.rfftfreq(window), power.mean(axis=0)

        signal = np.random.default_rng(42).normal(size=2**14)
        frequency, power = mean_spectrum(signal)
        path = mean_spectrum.path(signal)
        assert path.parent.name == "1"
        assert path.parent.parent.name == "__main__.mean_spectrum"
        assert path.parent.parent.parent.name == ".stashed"
        assert path.is_file()
        print(frequency.shape, power.shape, f"{{frequency.sum():.12g}}", f"{{power.sum():.12g}}")
        """,
        env={"PYTHONHASHSEED": "1"},
    )
    second = run_fresh(
        f"""
        import os
        import numpy as np
        import stashed

        os.chdir({str(tmp_path)!r})

        @stashed.cache
        def mean_spectrum(signal, *, window=1024):
            raise AssertionError("body should not execute on cache hit")

        signal = np.random.default_rng(42).normal(size=2**14)
        assert mean_spectrum.exists(signal)
        frequency, power = mean_spectrum(signal)
        print(frequency.shape, power.shape, f"{{frequency.sum():.12g}}", f"{{power.sum():.12g}}")
        """,
        env={"PYTHONHASHSEED": "2"},
    )
    assert first.strip() == second.strip()


def test_imported_function_and_dataclass_input_across_processes(tmp_path: Path) -> None:
    cached = stashed.cache(spectra, directory=tmp_path, ignore=("workers",))
    pop = Population(np.ones((2, 3)), ["a", "b"], 2.0)
    seeds = np.arange(4.0)
    expected = cached(seeds, pop, bins=7, workers=4)

    out = run_fresh(
        f"""
        import numpy as np
        import stashed
        from helper_funcs import Population, spectra

        cached = stashed.cache(spectra, directory={str(tmp_path)!r}, ignore=("workers",))
        pop = Population(np.ones((2, 3)), ["a", "b"], 2.0)
        seeds = np.arange(4.0)
        assert cached.exists(seeds, pop, bins=7, workers=99)
        result = cached(seeds, pop, bins=7, workers=99)
        print(result.tolist())
        """,
        env={"PYTHONHASHSEED": "12345"},
    )
    assert out.strip() == str(expected.tolist())


def test_default_cache_without_h5py(tmp_path: Path) -> None:
    run_fresh(f"""
        import sys
        sys.modules["h5py"] = None

        import stashed

        @stashed.cache(directory={str(tmp_path)!r})
        def compute():
            return 42

        assert compute() == compute() == 42
        assert compute.path().suffix == ".zip"
        try:
            stashed.HDF5Backend()
        except ImportError as exc:
            assert "stashed[hdf5]" in str(exc)
        else:
            raise AssertionError("HDF5Backend should require h5py")
    """)
