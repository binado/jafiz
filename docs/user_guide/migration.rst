Migration guides
================

Migrating from jafiz 0.4
------------------------

``directory`` now identifies one computation instead of a root shared by many
functions. Entries live directly under ``<directory>/<version>/``, and the call
digest no longer includes the function name or version. Moving or renaming a
function keeps its cache as long as the directory and version stay the same.
Without an explicit ``directory``, entries go to ``.jafiz/<module>.<qualname>``,
which still changes when the function moves.

If several functions shared one root, give each independent computation its own
directory:

.. code-block:: python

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

Reusing a directory and version for different computations returns the wrong
results for equivalent calls, and :meth:`~jafiz.CachedFunction.clear` on one
deletes the other's entries.

Existing digests changed, so moving old files into the new layout does not
migrate them. Expect one cold run after upgrading. Old directories are left
untouched, and you can delete them once the new cache is warm.

The digest now covers only the call. An entry copied from another directory or
version for an equivalent call has a matching digest, so ``jafiz`` can no longer
detect it with :exc:`~jafiz.DigestMismatchError`.

Migrating from thunk
--------------------

Replace the ``thunk`` dependency and imports with ``jafiz``. Replace
``ThunkError`` with :exc:`~jafiz.JafizError`. The default directory changed
from ``.thunk`` to ``.jafiz``. Caches written by thunk use the old layout and
digests, so expect one cold run.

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
     - ``jafiz.cache(f, directory="results/sim", version="2")``.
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
