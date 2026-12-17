Errors and failure safety
=========================

``jafiz`` distinguishes between API/signature misuse and runtime caching
failures, and guarantees that failed calls never corrupt or overwrite existing
cache entries.

Exception hierarchy
-------------------

All runtime domain errors raised deliberately by ``jafiz`` inherit from
:exc:`jafiz.JafizError`:

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Exception
     - Inherits from
     - When it is raised
   * - :exc:`~jafiz.JafizError`
     - ``Exception``
     - Base class for all runtime domain errors raised by ``jafiz``.
   * - :exc:`~jafiz.ValueTypeError`
     - ``JafizError``, ``TypeError``
     - Unsupported input or output type/dtype, cycle in a container or
       dataclass, unset dataclass field, invalid UTF-8 string, rejected JAX
       array (weakly typed, tracer, deleted, non-addressable, unsupported
       dtype/PRNG), restoring a 64-bit JAX array with X64 disabled, or a result
       that PickleZip cannot pickle.
   * - :exc:`~jafiz.StorageFormatError`
     - ``JafizError``, ``ValueError``
     - Unreadable entry file, failed ZIP checksum, a PickleZip entry with an
       unsupported format, wrong member layout, trailing data, or a pickle that
       cannot be restored, unsupported ``format_version``,
       malformed HDF5 structure or attributes, non-hard links inside an entry,
       non-regular file at the entry path, symlinked namespace/version
       directory, or a version directory escaping the configured root.
   * - :exc:`~jafiz.DigestMismatchError`
     - ``JafizError``, ``ValueError``
     - An existing entry's ``argument_digest`` disagrees with the requested
       call (for example a file swapped between calls) or, for HDF5, its recomputed payload
       hash disagrees with ``result_digest`` (tampered or corrupted content).
       A tampered PickleZip entry raises ``StorageFormatError`` instead.
   * - :exc:`~jafiz.CacheFileNotFoundError`
     - ``JafizError``, ``FileNotFoundError``
     - A backend's ``read_entry`` found no entry file, for example because it
       was deleted after the existence check. ``jafiz`` treats this as a cache
       miss and recomputes. Other ``FileNotFoundError`` exceptions raised while
       restoring a result propagate.

Standard Python exceptions are raised for non-domain failures:

- **Decoration-time misuse** (invalid ``directory``, ``version``, ``ignore``,
  or unsupported target callable) raises standard ``TypeError`` or
  ``ValueError``.
- **Call-binding mismatches** (missing required arguments or unexpected keyword
  arguments) raise standard ``TypeError``—even when a matching cache entry
  already exists.
- **Filesystem errors** (such as ``PermissionError`` or ``IsADirectoryError``
  when a directory occupies the entry path) propagate unchanged.

PickleZip needs result classes that are importable and compatible with their
saved state. If an entry cannot be restored after a class change, use
``refresh()`` or bump ``version``.

Path-aware diagnostics
----------------------

:exc:`~jafiz.ValueTypeError` messages for arguments and HDF5 results
identify the parameter or nested path where validation failed. PickleZip
reports an unpicklable result only as ``result: cannot pickle value: ...``:

.. code-block:: text

   x[0].arrays['bad'][0]: weakly typed JAX array; specify an explicit dtype with jax.numpy.asarray
   x.inner.tags[1]: unsupported value type object
   x.missing: unset dataclass field
   result['bad'][0]: dataclass outputs are not supported

Failure-safety guarantees
-------------------------

- **Unsupported inputs fail before execution.** Arguments are bound and hashed
  before the wrapped function runs, so an unsupported input never triggers an
  expensive computation.
- **Only an absent entry triggers computation.** Corrupt files, unknown format
  versions (:exc:`~jafiz.StorageFormatError`), swapped files
  (:exc:`~jafiz.DigestMismatchError`), tampered HDF5 content
  (:exc:`~jafiz.DigestMismatchError`) or tampered PickleZip content
  (:exc:`~jafiz.StorageFormatError`), and OS errors propagate immediately
  instead of silently recomputing.
- **Existing entries survive failures.** During :meth:`~jafiz.CachedFunction.refresh`,
  if the wrapped function raises, returns an unsupported output, or fails
  during writing/publication, any previously published entry on disk stays
  byte-for-byte intact and no temporary files are left behind.
- **Explicit recovery.** To recover from a corrupted or tampered entry, remove
  the file with ``f.invalidate(*args, **kwargs)`` or recompute it immediately
  with ``f.refresh(*args, **kwargs)``. Use ``f.clear()`` to remove all entries
  for the current version.
