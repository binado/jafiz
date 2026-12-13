# thunk

Persistent disk memoization for scientific Python functions. `@thunk.cache`
wraps synchronous Python functions in a typed `CachedFunction[P, R]` that hashes
bound runtime arguments with length-framed SHA-256 and stores results in
single-entry HDF5 files under `<directory>/<module>.<qualname>/<version>/<digest>.h5`.
See `README.md` for the user-facing workflow and contract.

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

Package is `src/thunk/`; private modules are underscore-prefixed and the public
API is re-exported in `__init__.py` (`__all__`).

- `_cache.py` — `cache` overloads, `CachedFunction[P, R]`, target and option validation, argument binding, and function execution
- `_entries.py` — `CacheNamespace` scopes entries to a function and version, `CacheEntry` manages one digest and file, and `CacheInfo` reports usage
- `_values.py` — runtime value checks and result validation without device transfers
- `_digest.py` — length-framed SHA-256 encoder shared by argument and result hashing
- `_storage.py` — single-entry HDF5 writer/reader (`/result` tree with indexed dict children, `format_version`, `argument_digest`, `result_digest`)
- `_jax.py` — optional lazy-imported JAX array and typed PRNG key support
- `_atomic.py` — single-file atomic publication via temp file + `os.replace`
- `_errors.py` — focused `ThunkError` hierarchy (`ValueTypeError`, `StorageFormatError`, `DigestMismatchError`)

## Conventions

- Type handling is strict: exact Python scalar/container types (`True`, `1`, and `1.0` stay distinct; no `list` ↔ `tuple` or subclass coercion).
- Never evaluate function annotations, inspect function bodies, use `pickle`, or import classes from disk.
- Keep NumPy-only usage free of JAX imports (`sys.modules.get("jax")` guard in `_jax.py`).
- Runtime domain errors subclass `ThunkError` in `_errors.py` and are exported; decoration-time API misuse and call binding raise standard `TypeError` / `ValueError`.
- Tests live in `tests/`; shared importable helpers live in `tests/helper_funcs.py`. Add a regression test with every fix.
- Ruff rules: `E4 E7 E9 F I UP`, target py312. Keep `ty check` clean.
- Keep `uv.lock` in sync with `pyproject.toml` (`uv lock`).

## Git

- Conventional Commits (`feat(scope): ...`, `fix: ...`).
- Never commit to `main`; work on a branch, commit and push when a task is done.
- Stage files by name, not `git add -A`.
