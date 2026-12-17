Storage, layout, and invalidation
=================================

Each cached call maps to one file. PickleZip is the default. Both built-in
backends use the same argument digest and publish entries atomically.

PickleZip for trusted caches
----------------------------

Use :class:`stashed.PickleZipBackend` for results such as named tuples or
dataclasses containing arrays. Define the class at module scope so Python
can find it when loading the entry in a new session.

.. code-block:: python

   from typing import NamedTuple

   import numpy as np
   import stashed


   class Stats(NamedTuple):
       mean: float
       samples: np.ndarray


   @stashed.cache
   def summarize(x: np.ndarray) -> Stats:
       return Stats(float(x.mean()), x)

.. warning::

   Loading a pickle can execute code. Only use PickleZip when you trust
   everyone who can write to the cache. CRC-32 detects accidental corruption
   and does not authenticate the writer.

Each ``.zip`` entry stores one uncompressed ``result.pkl`` member using
pickle protocol 5. The reader checks the format version and argument digest
in the ZIP comment, then reads the whole member into memory and verifies its
CRC-32 checksum before unpickling. Keep class names and dependencies
compatible across sessions, or bump the cache version. Changing backends
keeps the same call digest and selects a different file suffix.

Custom backends
---------------

Pass a :class:`stashed.Backend` instance to ``@stashed.cache(backend=...)``.
The backend chooses the result
types and file format. Argument hashing and atomic replacement stay in stashed.

Choose a unique suffix such as ``.data.zip`` for each incompatible format.
The suffix starts with a dot followed by an ASCII letter or digit, then
letters, digits, dots, underscores or hyphens. It determines which files
``cache_info()`` counts and ``clear()`` removes. Backends sharing a suffix
share the same files.

The backend can validate results before directory creation. Its writer receives
an existing temporary file with a ``.tmp`` suffix. Write to that exact path
and close it before returning. The reader should check the argument digest
and payload integrity on every hit. It must raise
:exc:`~stashed.CacheFileNotFoundError` only when the entry file is missing, which
``stashed`` treats as a cache miss. Any other exception, including a plain
``FileNotFoundError``, propagates. Pass an instance rather than the class. A
backend lacking ``validate_result``, ``write_entry``, ``read_entry`` or a string
``suffix`` raises ``TypeError`` when the decorator is applied. Only use backends whose loading behavior
you trust.

Directory layout
----------------

The layout is shown below. HDF5 uses the same path with a ``.h5`` suffix.

.. code-block:: text

   <directory>/<version>/<call-sha256>.zip

An explicit ``directory`` identifies the computation, so moving or renaming
the function keeps its entries. Without one, ``directory`` defaults to
``.stashed/<module>.<qualname>``. For example, a function ``mean_spectrum``
defined in a notebook or script (``__main__``) with default options writes to:

.. code-block:: text

   .stashed/__main__.mean_spectrum/1/<64-hex-digest>.zip

Functions imported from a module use that module's full dotted name, such as
``.stashed/mypkg.analysis.mean_spectrum/1/<digest>.zip``. Moving such a function
to another module changes its default directory and starts a cold cache.

Add ``.stashed/`` (or your configured ``directory``) to ``.gitignore`` so local
caches stay out of version control.

Invalidation and lifecycle
--------------------------

``stashed`` intentionally keeps invalidation explicit and predictable:

- **You own invalidation.** Bump ``version`` whenever the function body,
  closure state, library dependencies, or external data change in a way that
  affects results. There is no source-code hashing, AST inspection, dependency
  tracking, automatic expiry, or eviction.
- **Pass varying inputs explicitly.** Pass random seeds, JAX PRNG keys, and
  configuration parameters as function arguments. Passing only a filename string
  hashes the string itself and cannot detect edits to the file on disk.
- **Use one directory per computation.** Functions sharing an explicit
  ``directory`` and ``version`` share entries: equivalent calls can return
  another function's result, and ``clear()`` deletes both. With default
  directories, two notebooks or scripts can both define ``__main__.simulate``.
  Use distinct directories or import uniquely named functions from modules.
  The same caution applies to separate closures sharing a qualified name.
- **Version retention and ``clear()``.** Old version directories remain on disk
  until you remove them. Calling :meth:`~stashed.CachedFunction.clear` deletes
  only regular files matching ``<64-hex><backend suffix>`` inside the *current*
  version directory; other versions, subdirectories,
  symbolic links, and unrelated files (such as notes or custom ``.h5`` files)
  are preserved.

Single-entry HDF5 format
------------------------

To keep using existing ``.h5`` entries, install ``stashed[hdf5]`` and use
``@stashed.cache(backend=stashed.HDF5Backend())`` with the original directory
and version. The default backend ignores these entries and creates a new
``.zip`` file on a miss. Neither backend migrates or clears the other's files.

Each HDF5 file has three root attributes and a single root hard link named
``result``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Root item
     - Purpose
   * - ``attrs["format_version"]``
     - Integer storage format version (currently ``1``).
   * - ``attrs["argument_digest"]``
     - 64-character lowercase hex SHA-256 of the bound non-ignored
       arguments.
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

On a cache miss or :meth:`~stashed.CachedFunction.refresh`:

1. ``stashed`` executes the function. HDF5 validates result types up front.
   PickleZip checks picklability during serialization.
2. The backend writes the result to a hidden temporary file in the target
   version directory.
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

Before loading, ``stashed`` rejects symbolic links at the version and entry
paths, and at the ``<module>.<qualname>`` level of a default directory. An
explicit ``directory`` may itself be a symbolic link. A regular entry file is
required. Both built-in backends check the format version and argument digest.

The argument digest covers only the call. An entry copied from another
directory or version for an equivalent call has a matching digest and loads as
a hit, so ``stashed`` cannot detect it. Keep independent computations in
separate directories and do not copy entries between them. PickleZip checks the ZIP
member's CRC-32. HDF5 verifies hard links and compares the SHA-256 of the
restored result tree against ``result_digest``.

Both :meth:`~stashed.CachedFunction.clear` and :meth:`~stashed.CachedFunction.cache_info`
verify that the resolved version directory stays directly beneath the
cache directory before scanning it. Both skip symbolic links and unrelated files.
