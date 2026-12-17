# jafiz

*Já fiz* means “I already did it” in Portuguese.

Persistent disk memoization for scientific Python functions.

Full user guides and the API reference are available on
[Read the Docs](https://thunk.readthedocs.io/en/latest/).

## Installation

```console
uv add jafiz
# or
pip install jafiz
```

The base package requires NumPy. Install `jafiz[hdf5]` to use HDF5.
**Use a trusted cache directory.** The default backend loads pickles, which
can execute code.

## Quick start

Decorate an expensive deterministic computation with `@jafiz.cache`. Restart the
notebook kernel, tweak downstream plotting code, and run all cells again to load
the saved arrays from disk instead of recomputing them:

```python
import matplotlib.pyplot as plt
import numpy as np
import jafiz


# Cell 1
@jafiz.cache
def mean_spectrum(signal, *, window=1024):
    frames = signal.reshape(-1, window)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.fft.rfftfreq(window), power.mean(axis=0)


# Cell 2
signal = np.random.default_rng(42).normal(size=2**20)
frequency, power = mean_spectrum(signal)

# Cell 3
plt.plot(frequency, power, color="steelblue")
```

Passing `window=512` creates a separate entry. Editing the FFT algorithm
requires bumping `version`. Removing the decorator leaves an ordinary Python
function.

> **Contract:** For a deterministic function in a given cache directory and
> version, equivalent calls reuse a successfully stored result across Python
> sessions. Cache hits skip the function body and all side effects—keep
> plotting, logging that must run every time, and file exports outside the
> cached function.

## API

`jafiz.cache` supports bare decoration (`@jafiz.cache`), configured decoration
(`@jafiz.cache(...)`), and wrapping an existing function (`jafiz.cache(f, ...)`).
All three return a typed `CachedFunction[P, R]` that preserves `__wrapped__` and
function metadata.

```python
@jafiz.cache(directory="results/simulate", version="2", ignore=("workers", "verbose"))
def simulate(x, *, seed=42, workers=4, verbose=False): ...


result = simulate(x)
result = simulate.refresh(x)
present = simulate.exists(x)
location = simulate.path(x)
info = simulate.cache_info()
removed = simulate.invalidate(x)
simulate.clear()
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `directory` | `.jafiz/<module>.<qualname>` | Directory for one computation (`str` or path-like). Functions sharing a directory and version share entries. |
| `version` | `"1"` | Explicit computation revision, a single safe path component. |
| `ignore` | `()` | Parameter names excluded from the cache key; still passed to the function. |

### Operations

| Operation | Behavior |
| --- | --- |
| `f(*args, **kwargs) -> R` | Load and verify an existing entry, or compute and atomically publish on a miss. |
| `f.refresh(*args, **kwargs) -> R` | Always compute and atomically replace only this entry on success. |
| `f.exists(*args, **kwargs) -> bool` | Check for a regular file at the entry path without reading or validating contents. |
| `f.path(*args, **kwargs) -> Path` | Derive the entry path without filesystem access or execution. |
| `f.invalidate(*args, **kwargs) -> bool` | Delete one entry without reading it. Return `True` if removed and `False` if absent. |
| `f.cache_info() -> CacheInfo` | Count regular entry files and sum their sizes (`entries`, `size_bytes`) for this function's current version without reading their contents. |
| `f.clear() -> None` | Remove only jafiz entry files for this function's current version. |

Cache controls never consume keyword arguments from the wrapped call, even if
the wrapped function defines parameters named `self`, `directory`, `version`,
`ignore`, `refresh`, `exists`, `path`, `invalidate`, `cache_info`, or `clear`. Targets
must be synchronous Python functions with inspectable signatures and stable
names (not lambdas, generators, async functions, classes, bound methods, or
`functools.partial`).

## Cache layout and invalidation

Entries are stored under `<directory>/<version>/<call-sha256>.zip`. Without an
explicit `directory`, jafiz uses `.jafiz/<module>.<qualname>`:

```text
.jafiz/__main__.mean_spectrum/1/<digest>.zip    # default
results/simulate/2/<digest>.zip                 # directory="results/simulate", version="2"
```

An explicit directory keeps its entries when you move or rename the function.
A default directory changes with the function's module or name.

- **You own invalidation.** Bump `version` whenever code, closure state,
  dependencies, or external data change in a way that affects results. Pass
  random seeds, PRNG keys, and other varying inputs explicitly. A filename
  string alone cannot detect changes to file contents.
- **One directory per computation.** Functions that share an explicit
  `directory` and `version` share entries, so equivalent calls can return
  another function's result and `clear()` removes both. With default
  directories, two notebooks can both define `__main__.simulate`. Use distinct
  directories or import uniquely named functions from modules. The same applies
  to closures sharing a qualified name.
- **Lifecycle.** Old versions remain on disk until cleared explicitly. There is
  no source hashing, dependency tracking, automatic expiry, or eviction.
  `clear()` removes only matching entry files inside `<directory>/<version>`
  and preserves other versions and unrelated files.
- **Concurrency.** Concurrent misses can run the same function more than once.
  The last successful atomic replacement wins.
- **Git.** Add `.jafiz/` to `.gitignore` so local caches stay out of version
  control.

## Storage backends

The default `jafiz.PickleZipBackend()` accepts picklable results, including
dataclasses and named tuples. It stores the entire result
in one uncompressed ZIP member using pickle protocol 5. On a cache hit, jafiz reads
the full member into memory and verifies its CRC-32 checksum before unpickling.
Missing result classes and exceptions such as `ValueError` or `RuntimeError`
from restoration hooks propagate without recomputing the result.

Keep result classes importable under the same names across
sessions and bump `version` when their definitions become incompatible.

```python
from dataclasses import dataclass

import numpy as np
import jafiz


@dataclass
class Summary:
    mean: float
    samples: np.ndarray


@jafiz.cache
def summarize(x: np.ndarray) -> Summary:
    return Summary(float(x.mean()), x)
```

**To reuse existing HDF5 entries**, run `uv add 'jafiz[hdf5]'` and use
`@jafiz.cache(backend=jafiz.HDF5Backend())` with the same directory and
version. The default ignores existing `.h5` files and computes a new `.zip`
entry on the first call. No automatic migration takes place.

The backend controls result storage. Argument hashing and atomic writes
are shared. HDF5 (`.h5`) and PickleZip (`.zip`) can coexist in one cache.
`cache_info()` and `clear()` only see the selected backend's suffix.
Custom backends implement [`jafiz.Backend`](https://thunk.readthedocs.io/en/latest/reference/api.html#jafiz.Backend).

## Supported values, hashing, and storage costs

PickleZip accepts any picklable result. The table lists input hashing rules
and the narrower set of results supported by the optional HDF5 backend.

Arguments are bound once via `inspect.signature(f)` (without evaluating
annotations or inspecting the body). The SHA-256 digest covers the
non-ignored arguments in signature order using length framing. The directory
and version select where the entry lives and are not part of the digest. Equivalent calls—such as `f(1)`, `f(x=1)`, and `f(1, 2)`
for `def f(x, y=2)`—share an entry. Variadic `*args` and `**kwargs` are
supported.

| Runtime value | Input hashing | HDF5 output storage |
| --- | --- | --- |
| `None`, `bool`, `int`, `float`, `str` | Yes (`True`, `1`, `1.0` stay distinct) | Yes (`None` is a valid cached result) |
| `list`, `tuple` | Yes (type and order preserved) | Yes |
| `dict[str, ...]` | Yes (insertion order preserved) | Yes (indexed children for arbitrary string keys) |
| Dataclass instances | Yes (module, qualname, and fields) | Unsupported (`ValueTypeError`) |
| NumPy numeric and boolean scalars (`biufc`) | Yes (distinct from Python scalars and 0-D arrays) | Yes (dtype preserved) |
| NumPy arrays (`biufcUS` dtypes) | Yes (layout and endianness normalized) | Yes |
| JAX arrays and typed PRNG keys | Yes (optional `jafiz[jax]`) | Yes |

- **Storage and compute costs.** Each backend writes one file per entry.
  PickleZip checks CRC-32 on read. HDF5 verifies a SHA-256 result digest.
  Hashing is linear in input size, runs on every call so mutations are observed, and synchronizes JAX inputs to the host even on hits.
- **Integrity and failure safety.** Only an absent entry triggers computation.
  Invalid calls fail with `TypeError` even on hits; unsupported inputs or cycles
  fail with `ValueTypeError` and a nested path before execution. Writes go to a
  temporary file in the version directory and publish via atomic replacement so
  failed runs or serialization errors leave existing entries untouched. Corrupt
  files, unknown format versions (`StorageFormatError`), entries swapped
  between different calls (`DigestMismatchError`), and permission errors
  propagate without silent recomputation. An entry copied from another
  directory or version for an equivalent call has a matching digest and loads
  as a hit, so keep computations in separate directories. Calls, `refresh()`, `exists()`, and `invalidate()` reject
  symbolic links at the namespace, version, or entry path.

## JAX arrays and random keys

Install the optional integration (JAX 0.11.2 or newer):

```console
uv add 'jafiz[jax]'
# or
pip install 'jafiz[jax]'
```

NumPy arrays, JAX arrays, and typed PRNG keys are detected from runtime values,
including inside nested containers and dataclass inputs. Importing `jafiz` or
caching NumPy-only functions never imports JAX.

```python
import jax
import jax.numpy as jnp
import jafiz


@jafiz.cache
@jax.jit
def simulate(x: jax.Array, key: jax.Array, *, scale: float = 0.1) -> jax.Array:
    return x + scale * jax.random.normal(key, x.shape, dtype=x.dtype)


x = jnp.zeros((100, 3), dtype=jnp.float32)
key = jax.random.key(42, impl="threefry2x32")
result = simulate(x, key, scale=0.2)
```

These rules apply to argument hashing and HDF5 results. PickleZip delegates
result restoration to JAX, which may narrow 64-bit values if X64 is disabled.

- Supported numeric dtypes: `bool`, `int8/16/32/64`, `uint8/16/32/64`,
  `float16/32/64`, and `complex64/128`. Extended dtypes such as `bfloat16` and
  `float8` are rejected. Loading `int64`, `uint64`, `float64`, or `complex128`
  requires `JAX_ENABLE_X64=1` or `jax.config.update("jax_enable_x64", True)`;
  `jafiz` raises `ValueTypeError` instead of narrowing.
- Supported typed PRNG keys: `threefry2x32`, `threefry4x32`, `philox2x32`,
  `philox4x32`, `rbg`, and `unsafe_rbg` (including batched and empty arrays).
  Restoration uses the stored implementation regardless of JAX's current
  default. Legacy `uint32` keys are stored as ordinary numeric arrays; custom
  PRNG implementations are unsupported.
- Weakly typed arrays (for example `jnp.asarray(1)`), tracers, deleted arrays,
  and non-addressable arrays are rejected with an argument or nested path.
  Loading places arrays on JAX's default device without restoring sharding.

## Migrating from 0.4

`directory` now identifies one computation instead of a root shared by many
functions. Entries live directly under `<directory>/<version>/`, and the call
digest no longer includes the function name or version, so moving or renaming a
function keeps its cache when the directory and version stay the same.

If several functions shared one root, give each independent computation its own
directory:

```python
# 0.4: both functions shared "results"
@jafiz.cache(directory="results", version="2")
def simulate(x): ...


@jafiz.cache(directory="results")
def analyse(x): ...


# Now: one directory per computation
@jafiz.cache(directory="results/simulate", version="2")
def simulate(x): ...


@jafiz.cache(directory="results/analyse")
def analyse(x): ...
```

Reusing a directory and version for different computations returns the wrong
results for equivalent calls, and `clear()` on one deletes the other's entries.
Existing digests changed, so moving old files into the new layout does not
migrate them. Expect one cold run after upgrading. Old directories are left
untouched, and you can delete them once the new cache is warm.

## Migrating from thunk

Replace the `thunk` dependency and imports with `jafiz`. If you catch
`ThunkError`, use `JafizError`. The default cache directory is now `.jafiz`.
Caches written by thunk use the old layout and digests, so expect one cold run.

### Migration from 0.2.x

| 0.2.x workflow | Replacement |
| --- | --- |
| `thunk.cache(f, outdir="results/sim-v2")` | `jafiz.cache(f, directory="results/sim", version="2")` |
| `thunk.cache(f, outdir=..., refresh=True)` | Call `f.refresh(...)` for each forced recomputation |
| `Annotated[..., thunk.Skip()]` | `ignore=("parameter_name",)` |
| `thunk.fn(f).flatten(...)` followed by `cached(...)` | Call the decorated function directly |
| `Data`, `Static`, custom codecs, explicit save/load, locks, migration policies | Removed; convert to supported runtime values or pin `thunk<0.3` for those workflows |

There is no compatibility layer or automatic migration from 0.2.x caches. Leave
old directories untouched and expect one cold run after upgrading.

## Contributing

### Setup

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Just](https://just.systems/man/en/packages.html), then run:

```console
just setup
uv run prek install
```

The underlying command is `uv sync --all-groups` if Just is unavailable.

### Development

```console
just fmt        # uv run ruff check --fix . && uv run ruff format .
just lint       # uv run ruff check .
just typecheck  # uv run ty check
just test       # uv run pytest
just docs build # build Sphinx documentation (warnings are errors)
just hooks      # uv run prek run --all-files
just check      # full validation, tests, and package build
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
