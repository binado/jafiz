# stashed

Persistent disk memoization for scientific Python functions. `@stashed.cache`
wraps synchronous Python functions in a typed `CachedFunction[P, R]` that hashes
bound runtime arguments with length-framed SHA-256 and stores each result in one
file under `<directory>/<version>/<digest><suffix>`, where `directory` defaults
to `.stashed/<module>.<qualname>`. The digest excludes directory and version. The
default `PickleZipBackend` writes `.zip` files and unpickles on load, so cache
directories must be trusted. The optional `HDF5Backend` (`stashed[hdf5]`) writes
`.h5` files without pickle.
See `docs/` (tutorials and user guide) for the user-facing workflow and contract.

## Commands

Tooling is uv + just. Python >= 3.12.

- `just setup` — `uv sync --all-groups`
- `just test [args]` — pytest (e.g. `just test tests/test_cache.py -k name`)
- `just lint` / `just fmt` / `just fmt-check` — ruff
- `just typecheck` — `ty check` (covers `src` and `tests`)
- `just hooks` — run all prek hooks (`prek.toml`)
- `just check` — lint, format check, types, tests, build, lockfile check; run
  before committing. CI (`.github/workflows`) runs the same checks, including
  separate no-JAX and JAX CPU test matrices.

## Layout

Package is `src/stashed/`; private modules are underscore-prefixed and the public
API is re-exported in `__init__.py` (`__all__`).

- `_backend.py` — `Backend` protocol, lazy `HDF5Backend` wrapper, `DEFAULT_BACKEND`
- `_pickle_zip.py` — `PickleZipBackend`: single-member ZIP, protocol 5 pickle, digest in the ZIP comment
- `_cache.py` — `cache` overloads, `CachedFunction[P, R]`, target and option validation, argument binding, and function execution
- `_entries.py` — `CacheNamespace` scopes entries to a computation directory and version, `CacheEntry` manages one digest and file, and `CacheInfo` reports usage
- `_values.py` — runtime value checks and result validation without device transfers
- `_digest.py` — length-framed SHA-256 encoder shared by argument and result hashing
- `_storage.py` — HDF5 writer/reader (needs h5py, imported only by `HDF5Backend`) (`/result` tree with indexed dict children, `format_version`, `argument_digest`, `result_digest`)
- `_jax.py` — optional lazy-imported JAX array and typed PRNG key support
- `_atomic.py` — single-file atomic publication via temp file + `os.replace`
- `_errors.py` — focused `StashedError` hierarchy (`ValueTypeError`, `StorageFormatError`, `DigestMismatchError`)

## Conventions

- Type handling is strict: exact Python scalar/container types (`True`, `1`, and `1.0` stay distinct; no `list` ↔ `tuple` or subclass coercion).
- Never evaluate function annotations, inspect function bodies, or use `pickle` for argument hashing. Only `PickleZipBackend` unpickles, and `HDF5Backend` never imports classes from disk.
- Backends raise `CacheFileNotFoundError` only for a missing entry file (a cache miss). Other exceptions propagate. `backend` is validated at decoration time (`TypeError`).
- Keep the default path free of h5py imports.
- Keep NumPy-only usage free of JAX imports (`sys.modules.get("jax")` guard in `_jax.py`).
- Runtime domain errors subclass `StashedError` in `_errors.py` and are exported; decoration-time API misuse and call binding raise standard `TypeError` / `ValueError`.
- Tests live in `tests/`; shared importable helpers live in `tests/helper_funcs.py`. Add a regression test with every fix.
- Ruff rules: `E4 E7 E9 F I UP`, target py312. Keep `ty check` clean.
- Keep `uv.lock` in sync with `pyproject.toml` (`uv lock`).

## Git

- Conventional Commits (`feat(scope): ...`, `fix: ...`).
- Never commit to `main`; work on a branch, commit and push when a task is done.
- Stage files by name, not `git add -A`.
