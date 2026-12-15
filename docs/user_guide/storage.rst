Storage, layout, and invalidation
=================================

By default, each cached call maps to a single self-contained HDF5 file. There are no JSON
sidecars, lockfiles, databases, or duplicated input arrays.

PickleZip for trusted caches
----------------------------

Use :class:`thunk.PickleZipBackend` for results such as named tuples or
dataclasses containing arrays. Define the class at module scope so Python
can find it when loading the entry in a new session.

.. code-block:: python

   from typing import NamedTuple

   import numpy as np
   import thunk


   class Stats(NamedTuple):
       mean: float
       samples: np.ndarray


   @thunk.cache(backend=thunk.PickleZipBackend())
   def summarize(x: np.ndarray) -> Stats:
       return Stats(float(x.mean()), x)

.. warning::

   Loading a pickle can execute code. Only use PickleZip when you trust
   everyone who can write to the cache. CRC-32 detects accidental corruption
   and does not authenticate the writer.

Each ``.zip`` entry stores one uncompressed ``result.pkl`` member using
pickle protocol 5. The reader checks the format version and argument digest
in the ZIP comment before loading the result. Keep class names and dependencies
compatible across sessions, or bump the cache version. Changing backends
keeps the same call digest and selects a different file suffix.

Custom backends
---------------

Pass a :class:`thunk.Backend` instance to ``@thunk.cache(backend=...)``.
The default is :class:`thunk.HDF5Backend`. The backend chooses the result
types and file format. Argument hashing and atomic replacement stay in thunk.

Choose a unique suffix such as ``.data.zip`` for each incompatible format.
The suffix starts with a dot followed by an ASCII letter or digit, then
letters, digits, dots, underscores or hyphens. It determines which files
``cache_info()`` counts and ``clear()`` removes. Backends sharing a suffix
share the same files.

The backend can validate results before directory creation. Its writer receives
an existing temporary file with a ``.tmp`` suffix. Write to that exact path
and close it before returning. The reader should check the argument digest
and payload integrity on every hit. Only use backends whose loading behavior
you trust. The rest of this page describes the default backend.

Directory layout
----------------

Entries are stored under:

.. code-block:: text

   <directory>/<module>.<qualname>/<version>/<call-sha256>.h5

For example, a function ``mean_spectrum`` defined in a notebook or script
(``__main__``) with default options writes to:

.. code-block:: text

   .thunk/__main__.mean_spectrum/1/<64-hex-digest>.h5

Functions imported from a module use that module's full dotted name, such as
``.thunk/mypkg.analysis.mean_spectrum/1/<digest>.h5``.

Add ``.thunk/`` (or your configured ``directory``) to ``.gitignore`` so local
caches stay out of version control.

Invalidation and lifecycle
--------------------------

``thunk`` intentionally keeps invalidation explicit and predictable:

- **You own invalidation.** Bump ``version`` whenever the function body,
  closure state, library dependencies, or external data change in a way that
  affects results. There is no source-code hashing, AST inspection, dependency
  tracking, automatic expiry, or eviction.
- **Pass varying inputs explicitly.** Pass random seeds, JAX PRNG keys, and
  configuration parameters as function arguments. Passing only a filename string
  hashes the string itself and cannot detect edits to the file on disk.
- **Watch for namespace collisions.** Two notebooks or scripts sharing the same
  ``directory`` can both define ``__main__.simulate``. Use distinct
  ``directory`` roots per project/notebook, or import uniquely named functions
  from modules. The same caution applies to separate closures sharing a
  qualified name.
- **Version retention and ``clear()``.** Old version directories remain on disk
  until you remove them. Calling :meth:`~thunk.CachedFunction.clear` deletes
  only regular files matching ``<64-hex>.h5`` inside the function's *current*
  version directory; neighboring functions, other versions, subdirectories,
  symbolic links, and unrelated files (such as notes or custom ``.h5`` files)
  are preserved.

Single-entry HDF5 format
------------------------

Every cache entry is an HDF5 file with three root attributes and a single root
hard link named ``result``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Root item
     - Purpose
   * - ``attrs["format_version"]``
     - Integer storage format version (currently ``1``).
   * - ``attrs["argument_digest"]``
     - 64-character lowercase hex SHA-256 of the function namespace, version,
       and bound non-ignored arguments.
   * - ``attrs["result_digest"]``
     - 64-character lowercase hex SHA-256 of the stored ``/result`` tree.
   * - ``/result``
     - Hard-linked HDF5 group or dataset encoding the returned value.

Inside ``/result``:

- ``None`` is stored as an empty group with ``kind="none"``.
- Python ``bool``, ``int``, ``float``, and ``str`` scalars are stored as empty
  groups with ``kind="scalar"``, ``type``, and JSON-encoded ``value`` (encoding
  non-finite floats as ``"NaN"``, ``"Infinity"``, and ``"-Infinity"``).
- ``list`` and ``tuple`` containers are stored as groups with ``kind="list"``
  or ``kind="tuple"`` and contiguous integer-named children ``"0"``, ``"1"``,
  ``"2"``, ...
- ``dict`` containers are stored as groups with ``kind="dict"``, a JSON array
  attribute ``keys`` preserving insertion order, and integer-named children
  ``"0"``, ``"1"``, ... so arbitrary string keys (including ``""``, ``"/"``,
  and ``".."``) never collide with HDF5 path rules.
- NumPy numeric and boolean scalars use zero-dimensional datasets tagged
  with ``numpy_scalar_dtype``. The NumPy type code distinguishes them from
  untagged zero-dimensional arrays and preserves the scalar type on a hit.
- NumPy numeric and fixed-width byte-string arrays are stored directly as HDF5
  datasets. Fixed-width Unicode arrays (dtype kind ``U``) are stored as
  ``<u4`` code-point datasets tagged with ``numpy_dtype`` so full Unicode
  characters round-trip without HDF5 ASCII limitations.
- JAX numeric arrays and typed PRNG keys are stored as datasets tagged with
  ``jax_kind`` (``"array"`` or ``"prng_key"``) and, for keys, ``jax_impl``.

Atomic publication
------------------

On a cache miss or :meth:`~thunk.CachedFunction.refresh`:

1. ``thunk`` executes the wrapped function and validates the return value
   before touching the filesystem (without copying arrays or transferring JAX
   arrays off-device).
2. The result is written to a hidden temporary file in the target version
   directory while computing ``result_digest`` in the same pass.
3. Permissions are matched to an existing destination file (or the process
   umask for new files), and ``os.replace`` atomically publishes the entry.
4. Any exception during computation, validation, serialization, or publication
   cleans up the temporary file and leaves any previous entry untouched.

Concurrent misses can execute the same computation more than once. Each
writer publishes a complete file, and the last successful replacement wins.
An in-progress computation can recreate an entry after ``invalidate()`` or
``clear()``. The counts from ``cache_info()`` may change during a scan.

Integrity and filesystem safety
-------------------------------

On every cache hit, ``thunk`` checks:

- neither the function namespace directory nor the version directory is a
  symbolic link;
- the entry path is a regular file (symbolic links are rejected);
- ``format_version`` matches the supported version, ``/result`` is the sole
  root member, and all container links are hard links;
- ``argument_digest`` matches the digest computed for the current call; and
- the SHA-256 recomputed while reading ``/result`` matches ``result_digest``.

Both :meth:`~thunk.CachedFunction.clear` and :meth:`~thunk.CachedFunction.cache_info`
verify that the resolved version directory stays two levels beneath the
configured cache root before scanning it. Both skip symbolic links and unrelated files.
