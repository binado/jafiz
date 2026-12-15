Migrating from thunk
====================

Replace the ``thunk`` dependency and imports with ``jafiz``. Replace
``ThunkError`` with :exc:`~jafiz.JafizError`. The default directory changed
from ``.thunk`` to ``.jafiz``. To reuse the default HDF5 cache from thunk
0.3, install ``jafiz[hdf5]`` and use
``@jafiz.cache(directory=".thunk", backend=jafiz.HDF5Backend())``.

Migrating from 0.2.x
--------------------

``thunk`` was refactored from a schema-driven persistence library
(``thunk.fn``, ``Data``, ``Static``, ``Skip``, lockfiles) into focused
persistent disk memoization via :func:`jafiz.cache`.

There is no compatibility layer or automatic migration from 0.2.x cache
directories. Attempting to read an older 0.2.x HDF5 file raises
:exc:`~jafiz.StorageFormatError`. Leave old directories untouched and expect
one cold run after upgrading, or pin ``thunk<0.3`` if you rely on the removed
persistence workflows.

Workflow mapping
----------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - 0.2.x workflow
     - Replacement
   * - ``thunk.cache(f, outdir="results/sim-v2")``
     - ``jafiz.cache(f, directory="results", version="2")`` with automatic
       ``<module>.<qualname>`` namespacing.
   * - ``thunk.cache(f, outdir=..., refresh=True)``
     - Call ``f.refresh(*args, **kwargs)`` for each forced recomputation.
   * - ``Annotated[..., thunk.Skip()]``
     - ``ignore=("parameter_name",)`` on :func:`jafiz.cache`.
   * - ``thunk.fn(f).flatten(...)`` followed by ``cached(...)``
     - Decorate and call the function directly with :func:`jafiz.cache`.
   * - ``Data``, ``Static``, custom codecs, explicit save/load, lockfiles,
       migration policies
     - Removed. Convert inputs/outputs to supported runtime values (see
       :doc:`values`) or pin ``thunk<0.3``.

Removed APIs
------------

The following public symbols and dependencies were removed:

- ``thunk.fn``, ``FunctionPersistence``, ``Data``, ``Static``, ``Skip``,
  ``DataSerializer``, ``DataDeserializer``, ``DataValidator``, ``Extras``,
  ``Missing``, and lockfile helpers (``save_locked``, ``load_lock``).
- Superseded exceptions: ``SpecError``, ``SchemaMismatchError``,
  ``SerializerContractError``, ``OutputCodecError``, and
  ``ReconstructionError``.
- The ``pydantic`` runtime dependency.
