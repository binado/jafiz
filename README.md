# stashed

Persistent disk memoization for scientific Python functions.

`@stashed.cache` saves each result to disk, keyed by a SHA-256 hash of the
call's arguments, so restarting a notebook or rerunning a script loads the
saved result instead of recomputing it.

## Installation

```console
uv add stashed
# or
pip install stashed
```

Requires Python 3.12 or newer. Optional extras: `stashed[hdf5]` for
pickle-free HDF5 storage and `stashed[jax]` for JAX arrays and random keys.

## Usage

```python
import numpy as np
import stashed


@stashed.cache
def mean_spectrum(signal, *, window=1024):
    frames = signal.reshape(-1, window)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.fft.rfftfreq(window), power.mean(axis=0)


signal = np.random.default_rng(42).normal(size=2**20)
frequency, power = mean_spectrum(signal)  # computed once, then loaded from disk
```

Results are stored under `.stashed/` by default. Bump the cache version when
the function's code changes, and add `.stashed/` to `.gitignore`:

```python
@stashed.cache(directory="results/spectrum", version="2")
def mean_spectrum(signal, *, window=1024): ...
```

The default backend uses pickle, so only load caches you trust.

## Documentation

The [documentation](https://thunk.readthedocs.io/en/latest/) has a quickstart,
step-by-step tutorials, user guides (hashing rules, storage backends, JAX,
errors, migrating from `jafiz` or `thunk`), and the API reference.

## Development

Install [uv](https://docs.astral.sh/uv/) and [Just](https://just.systems/), then:

```console
just setup   # uv sync --all-groups
just check   # lint, format check, types, tests, build, lockfile check
```

See the [development guide](https://thunk.readthedocs.io/en/latest/development.html)
for all commands and conventions.

## License

MIT. See [LICENSE](LICENSE).
