# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-17

### Added

- Step-by-step tutorials on iterating on a computation and working with
  cached results, and a development guide, in the documentation. The README
  now points to the documentation for details.

### Changed

- **Breaking change** — Rename the distribution and import from `jafiz` to
  `stashed`, and `JafizError` to `StashedError`. The default cache directory
  is now `.stashed`. The repository moves to `binado/stashed`.
- **Breaking change** — An explicit `directory` now identifies one
  computation. Entries live under `<directory>/<version>/<digest>` without a
  `<module>.<qualname>` level, so moving or renaming a function keeps its
  cache. Without `directory`, entries go to `.stashed/<module>.<qualname>`.
  Functions that shared a root need distinct directories: reusing a directory
  and version shares entries and `clear()`.
- **Breaking change** — The call digest no longer includes the function
  namespace or version. Existing entries are not found, so expect one cold
  run. An entry copied from another directory or version for an equivalent
  call is no longer detected as a mismatch.

## [0.4.0] - 2026-12-15

### Added

- Choose result storage with `@jafiz.cache(backend=...)` and implement
  custom single-file formats with the `Backend` protocol. `Backend`,
  `HDF5Backend` and `PickleZipBackend` are exported.
- `CacheFileNotFoundError` signals a missing entry file from `read_entry`.
  Only it counts as a cache miss. Other `FileNotFoundError` exceptions raised
  while restoring a result now propagate.
- Dataclass and named-tuple results are cacheable with the default backend.

### Changed

- **Breaking change** — Rename the distribution and import from `thunk` to
  `jafiz`, and `ThunkError` to `JafizError`. The default cache directory is
  now `.jafiz`. Pass `directory=".thunk"` to reuse the old location.
- **Breaking change** — `PickleZipBackend` is now the default. Use trusted
  cache directories because loading pickle can execute code. Existing `.h5`
  files are ignored unless you install `jafiz[hdf5]` and select
  `backend=jafiz.HDF5Backend()`. There is no automatic migration, and
  `cache_info()` and `clear()` do not see old `.h5` files.
- **Breaking change** — `h5py` is no longer a base dependency. Install
  `jafiz[hdf5]` to use `HDF5Backend`.
- Invalid `backend` arguments, such as a class instead of an instance, raise
  `TypeError` when the decorator is applied.

## [0.3.0] - 2026-12-13

### Added

- Support NumPy numeric and boolean scalar arguments and results while
  preserving dtype and distinguishing them from Python scalars and 0-D arrays.
- Add `f.invalidate(*args, **kwargs)` to remove one entry and `f.cache_info()`
  to return the entry count and total bytes for the current function version.
- Sphinx documentation published to Read the Docs (`.readthedocs.yaml`,
  `docs/`), with a `docs` dependency group, `just docs build|open`, and a CI
  job that builds the docs with warnings as errors. Docstrings on `cache`,
  `CachedFunction`, and the exception hierarchy were expanded for the API
  reference.

### Changed

- **Breaking:** Refactored `thunk` around persistent disk memoization with
  `@thunk.cache` and `CachedFunction[P, R]`.
  - Support bare `@thunk.cache`, configured
    `@thunk.cache(directory=..., version=..., ignore=...)`, and functional
    `thunk.cache(f, ...)` with typed `refresh`, `exists`, `path`, and `clear`
    management methods.
  - Organize cache entries under
    `<directory>/<module>.<qualname>/<version>/<call-sha256>.h5` (default
    directory `.thunk`, version `"1"`).
  - Hash runtime arguments directly in signature order (including variadic
    `*args`/`**kwargs` and dataclass instances) with a shared length-framed
    SHA-256 encoder; store only the `/result` tree plus `format_version`,
    `argument_digest`, and `result_digest` root attributes in a single HDF5
    entry file using indexed children for arbitrary dictionary keys.
  - Dropped the `pydantic` runtime dependency; retained `numpy` and `h5py`
    with optional `thunk[jax]`.

### Fixed

- Include the function namespace and version in the digest so files copied
  between functions or versions fail verification even for identical arguments.
  Earlier development builds will have a cold cache after this change.
- Reject symlinks at individual entry paths and avoid changing the process
  umask when creating cache files.

### Removed

- **Breaking:** Removed the general persistence API: `thunk.fn`,
  `FunctionPersistence`, `Data`, `Static`, `Skip`, `DataSerializer`,
  `DataDeserializer`, `DataValidator`, `Extras`, `Missing`, explicit input/opts
  save/load, lockfiles, and superseded error classes (`SpecError`,
  `SchemaMismatchError`, `SerializerContractError`, `OutputCodecError`,
  `ReconstructionError`). There is no compatibility layer or automatic
  migration from 0.2.x caches.

## [0.2.0] - 2026-10-07

### Added

- `FunctionPersistence.output_path()` for content- and schema-derived output
  filenames without touching the filesystem or executing the function.
- `FunctionPersistence.cached()` and `thunk.cache()` for content-addressed disk
  caching. Entries live at `<outdir>/<digest>.h5`, are created on a miss, and are
  validated against their schema and argument digests on a hit; `refresh=True`
  recomputes and atomically replaces an entry.
- `FunctionPersistence.save_locked()` and `load_lock()`, which record each
  group's relative path, digest, and schema fingerprints in a versioned
  `<digest>.lock.json` and verify them before restoring.

### Changed

- Options files now contain only serialized option values, dropping the metadata
  envelope that recorded prior schemas; legacy envelopes are not supported.
  `load_opts()` still checks names and values against current annotations but
  cannot detect historical schema changes, so use a lockfile when exact persisted
  schemas matter.

### Fixed

- New `DigestMismatchError` for content or combined-key disagreements between
  stored groups and their lockfile or cache key.

## [0.1.1] - 2026-10-07

### Added

- Optional JAX integration (`thunk[jax]`) that persists `jax.Array` values and
  typed PRNG keys to HDF5, including batched and empty key arrays. Typed keys
  restore using their stored implementation, and unsupported dtypes raise
  `ValueTypeError` instead of narrowing.

### Fixed

- Support parameterized `numpy.typing.NDArray[...]` annotations, which
  previously fell through to an "unsupported annotation" error. Wrong arity now
  raises a clear `SpecError` instead of `TypeError`.

## [0.1.0] - 2026-10-06

### Added

- `thunk.fn`, which derives save/load methods from a function's signature and
  type annotations without running its body, returning a `FunctionPersistence`.
- `Data`, `Static` and `Skip` markers to route parameters to HDF5, JSON, or
  call-time supply, plus `DataSerializer` and `DataValidator` markers.
- HDF5 (h5py) and JSON (pydantic) storage backends with atomic file writes.
- Strict validation (no `int` to `float`, no `list` and `tuple` coercion) and a
  `ThunkError` exception hierarchy.
- Typed package (`py.typed`) for Python 3.12 to 3.14.

[Unreleased]: https://github.com/binado/stashed/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/binado/stashed/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/binado/stashed/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/binado/stashed/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/binado/stashed/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/binado/stashed/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/binado/stashed/releases/tag/v0.1.0
