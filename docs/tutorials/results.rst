Caching structured results
==========================

Real analyses rarely return a single array. This tutorial starts with plain
containers, moves to named tuples and dataclasses, and then looks at how
results are stored: the default pickle-based backend, the pickle-free HDF5
backend, and a backend of your own.

Step 1: containers work out of the box
--------------------------------------

The default backend, :class:`stashed.PickleZipBackend`, stores any picklable
result. Tuples, lists, and dicts of arrays and numbers need nothing special:

.. code-block:: python

   import numpy as np
   import stashed


   @stashed.cache(directory="cache/histogram")
   def histogram(samples, *, bins=32):
       counts, edges = np.histogram(samples, bins=bins)
       return {"counts": counts, "edges": edges, "total": int(counts.sum())}


   samples = np.random.default_rng(1).normal(size=10_000)
   result = histogram(samples)
   result["total"]  # 10000, on a miss and on a hit

Each entry is a single uncompressed ZIP file holding one pickle. On a hit,
``stashed`` reads the whole file into memory and checks its CRC-32 checksum
before unpickling, so a truncated or damaged file is reported instead of
loaded.

Step 2: named tuples and the importable-class rule
--------------------------------------------------

A named tuple gives fields names without changing the shape of the code:

.. code-block:: python

   from typing import NamedTuple


   class Stats(NamedTuple):
       mean: float
       samples: np.ndarray


   @stashed.cache(directory="cache/stats")
   def summarize(x):
       return Stats(float(x.mean()), x)


   stats = summarize(samples)
   stats.mean

A pickle stores the class by name, such as ``__main__.Stats``, and not its
code. To load the entry in a new session, Python must find a class under that
name again. Define result classes at module scope, and in a notebook run the
cell defining ``Stats`` before calling ``summarize``.

If the class is missing, the error from pickle comes through unchanged and
nothing is recomputed:

.. code-block:: python

   del Stats  # as if the class were renamed or not yet defined
   summarize(samples)
   # AttributeError: Can't get attribute 'Stats' on <module '__main__' ...>

Errors raised by the class while it is being restored, such as ``ValueError``
or ``RuntimeError``, propagate the same way. Fix the cause, for example by
defining the class again. If the class changed on purpose, call
``summarize.refresh(samples)`` or bump ``version`` so the entries are written
with the new class.

Step 3: dataclasses as configuration inputs
-------------------------------------------

Dataclasses work well for bundling the settings of a computation. As inputs,
they are hashed by their class's module and qualified name and by each field's
name and value:

.. code-block:: python

   from dataclasses import dataclass


   @dataclass(frozen=True)
   class GridConfig:
       bins: int
       bounds: tuple[float, float]


   @stashed.cache(directory="cache/grid")
   def binned(samples, cfg):
       return np.histogram(samples, bins=cfg.bins, range=cfg.bounds)


   binned(samples, GridConfig(bins=32, bounds=(-4.0, 4.0)))
   binned(samples, GridConfig(bins=32, bounds=(-4.0, 4.0)))  # hit: same values
   binned(samples, GridConfig(bins=64, bounds=(-4.0, 4.0)))  # miss: new entry

Two different dataclass types with the same fields never share an entry. Field
values follow the same strict rules as plain arguments, so ``bins=32`` and
``bins=32.0`` are different keys. With PickleZip, a dataclass can also be the
result, as long as its class stays importable (step 2).

Step 4: trust and the pickle backend
------------------------------------

Unpickling can run arbitrary code. Only point PickleZip at cache directories
that you and people you trust write to. The CRC-32 check catches accidental
damage, not deliberate edits. Use the HDF5 backend from the next step when
caches are shared more widely or when you want files that other tools can
read.

Step 5: switch to the HDF5 backend
----------------------------------

The HDF5 backend stores results as HDF5 groups and datasets and never runs
pickle. It needs the ``hdf5`` extra (``uv add 'stashed[hdf5]'`` or
``pip install 'stashed[hdf5]'``). Select it with ``backend``:

.. code-block:: python

   @stashed.cache(directory="cache/histogram", backend=stashed.HDF5Backend())
   def histogram(samples, *, bins=32):
       counts, edges = np.histogram(samples, bins=bins)
       return {"counts": counts, "edges": edges, "total": int(counts.sum())}


   histogram(samples)  # miss: writes cache/histogram/1/<digest>.h5

Switching backends keeps the same digest but changes the file suffix, so the
first call after the switch computes a new ``.h5`` entry next to the old
``.zip`` one. The two formats can live in one directory. Each backend's
``cache_info()`` and ``clear()`` only see files with its own suffix, and
neither converts the other's files.

HDF5 stores a narrower set of results: ``None``, ``bool``, ``int``, ``float``,
``str``, lists, tuples, dicts with string keys, NumPy arrays and scalars, and
JAX arrays and typed keys. Named tuples and dataclasses are rejected before
anything is written:

.. code-block:: python

   class Moments(NamedTuple):
       mean: float
       std: float


   @stashed.cache(directory="cache/moments", backend=stashed.HDF5Backend())
   def moments(x):
       return Moments(float(x.mean()), float(x.std()))


   moments(samples)
   # ValueTypeError: result: unsupported value type Moments

Return a dict such as ``{"mean": ..., "std": ...}`` or a plain tuple instead. On every hit,
the HDF5 backend recomputes a SHA-256 digest of the stored result and compares
it with the one saved at write time, so edited content raises
:exc:`~stashed.DigestMismatchError`. :doc:`/user_guide/storage` documents the
file layout.

Step 6: write your own backend
------------------------------

A backend is any object with a ``suffix`` and three methods; see
:class:`stashed.Backend`. ``stashed`` still hashes the arguments, picks the
file name, and publishes the file atomically. The backend only turns a result
into a file and back. Here is a pickle-free backend for dicts of NumPy arrays,
using NumPy's ``.npz`` format:

.. code-block:: python

   import zipfile


   class NpzBackend:
       """Store a dict of NumPy arrays in an uncompressed .npz file."""

       suffix = ".npz"

       def validate_result(self, result, /):
           if type(result) is not dict or not all(
               type(key) is str and type(value) is np.ndarray
               for key, value in result.items()
           ):
               raise stashed.ValueTypeError("result: expected dict[str, numpy.ndarray]")

       def write_entry(self, path, result, argument_digest, /):
           with open(path, "wb") as stream:
               np.savez(stream, __digest__=np.array(argument_digest), **result)

       def read_entry(self, path, expected_argument_digest, /):
           try:
               archive = np.load(path, allow_pickle=False)
           except FileNotFoundError as exc:
               raise stashed.CacheFileNotFoundError(path) from exc
           except (zipfile.BadZipFile, ValueError) as exc:
               raise stashed.StorageFormatError(f"{path}: {exc}") from exc
           with archive:
               if str(archive["__digest__"]) != expected_argument_digest:
                   raise stashed.DigestMismatchError(f"{path}: argument digest mismatch")
               return {key: archive[key] for key in archive.files if key != "__digest__"}


   @stashed.cache(directory="cache/edges", backend=NpzBackend())
   def edges(samples, *, bins=32):
       counts, edges = np.histogram(samples, bins=bins)
       return {"counts": counts, "edges": edges}


   edges(samples)  # writes cache/edges/1/<digest>.npz

Each method has one job:

- ``suffix`` names the file format. Pick one that no other backend in the same
  directory uses, because ``cache_info()`` and ``clear()`` select files by it.
- ``validate_result`` runs after the function returns and before any file is
  created. Raise :exc:`~stashed.ValueTypeError` for results the format can't
  hold.
- ``write_entry`` receives a temporary ``.tmp`` path that already exists.
  Write to exactly that path and close it. ``stashed`` then renames it into
  place, so a failed write never replaces a good entry.
- ``read_entry`` raises :exc:`~stashed.CacheFileNotFoundError` only when the
  file is missing, which ``stashed`` treats as a miss. It should check that the
  stored argument digest matches, so a file copied to the wrong name is
  reported, and raise any other error for unreadable files.

Pass an instance, not the class. A backend missing one of the methods or a
string ``suffix`` raises ``TypeError`` when the decorator is applied.
