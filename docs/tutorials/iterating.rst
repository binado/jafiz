Iterating on a cached analysis
==============================

This tutorial follows one cached function through a typical analysis: the first
run, repeated runs, changes to the algorithm, and the occasional broken file.
Each step adds one idea. Run the snippets in a notebook or a script, in an
empty working directory.

Step 1: cache an expensive step
-------------------------------

Start with a smoothing step that we pretend is slow. The ``print`` call shows
when the body actually runs:

.. code-block:: python

   import numpy as np
   import stashed


   @stashed.cache(directory="cache/smooth")
   def smooth(signal, *, width=5):
       print("computing")
       return np.convolve(signal, np.ones(width) / width, mode="same")


   signal = np.random.default_rng(0).normal(size=1000)

   smoothed = smooth(signal)  # prints "computing" and writes a file
   smoothed = smooth(signal)  # prints nothing: loaded from disk

The second call never enters the function body. That is the core contract of
``stashed``: for the same directory and version, an equivalent call returns the
stored result and skips the body with all its side effects. Keep plots, log
lines that must always appear, and file exports outside cached functions.

Restart the kernel and run the cell again. The call still prints nothing,
because the result lives on disk, not in memory.

We passed ``directory="cache/smooth"`` to choose where entries live. Without
it, ``stashed`` uses ``.stashed/<module>.<qualname>``, here
``.stashed/__main__.smooth``. An explicit directory survives renaming or moving
the function. Add the cache directory to ``.gitignore`` so results stay out of
version control.

Step 2: see which calls share an entry
--------------------------------------

``stashed`` binds the arguments to the signature, fills in defaults, and hashes
the result. Calls that bind to the same values share one entry:

.. code-block:: python

   smooth(signal)                  # hit
   smooth(signal, width=5)         # hit: the default made explicit
   smooth(signal=signal, width=5)  # hit: keyword instead of positional
   smooth(signal, width=9)         # prints "computing": a new entry

The hash covers the argument values, not their identity. Mutating ``signal``
in place, or building a new array with different values, gives a miss on the
next call. An array with the same values, dtype, and shape gives a hit, whatever
its memory layout or byte order. :doc:`/user_guide/values` lists every
supported type and the exact equivalence rules.

Step 3: look inside the cache
-----------------------------

The decorated object is a :class:`stashed.CachedFunction`. Besides calling it,
you can ask where an entry lives and whether it exists, without running the
function:

.. code-block:: python

   smooth.path(signal)
   # PosixPath('cache/smooth/1/<64-hex-digest>.zip')

   smooth.exists(signal, width=9)  # True
   smooth.exists(signal, width=3)  # False: never computed

   smooth.cache_info()
   # CacheInfo(entries=2, size_bytes=16700)

The path has three parts: the directory, the version (``"1"`` by default), and
a SHA-256 digest of the arguments. :meth:`~stashed.CachedFunction.path` only
computes the name, :meth:`~stashed.CachedFunction.exists` only checks for a
file, and :meth:`~stashed.CachedFunction.cache_info` only counts files and
sizes. None of them reads the stored results.

Step 4: ignore parameters that don't change the result
------------------------------------------------------

Suppose we add a ``verbose`` flag. It changes what gets printed, not what gets
returned, so it should not split the cache. List it in ``ignore``:

.. code-block:: python

   @stashed.cache(directory="cache/smooth", ignore=("verbose",))
   def smooth(signal, *, width=5, verbose=False):
       if verbose:
           print(f"smoothing {signal.size} samples")
       return np.convolve(signal, np.ones(width) / width, mode="same")


   smooth(signal, verbose=True)   # hit, from step 1
   smooth(signal, verbose=False)  # hit, same entry

Ignored parameters are left out of the digest but still passed to the function
on a miss. Because the digest only covers the remaining arguments, adding an
ignored parameter kept the entries from steps 1 and 2. Typical candidates are
worker counts, progress bars, and logging flags. Every name in ``ignore`` must
exist in the signature, or decoration fails with ``ValueError``.

Step 5: change the algorithm, bump the version
----------------------------------------------

Now switch to a Gaussian kernel. The arguments are the same, so without further
action ``smooth(signal)`` would keep returning the old box-filter results.
``stashed`` does not look at source code; you tell it the computation changed
by bumping ``version``:

.. code-block:: python

   @stashed.cache(directory="cache/smooth", version="2", ignore=("verbose",))
   def smooth(signal, *, width=5, verbose=False):
       x = np.arange(width) - (width - 1) / 2
       kernel = np.exp(-0.5 * (x / (width / 4)) ** 2)
       return np.convolve(signal, kernel / kernel.sum(), mode="same")


   smooth(signal)       # miss: computes into cache/smooth/2/
   smooth.cache_info()  # CacheInfo(entries=1, ...): only version 2 counts

Bump the version whenever the results would change for the same arguments: an
edited body, a different library version that matters, new values in a global
or closure, or edited input files. If a function reads a file by name, the
digest covers the name, not the contents, so either pass the data itself or
bump the version when the file changes.

Version 1 stays on disk under ``cache/smooth/1`` until you remove it.
``stashed`` never expires or evicts entries. Once you no longer need the old
results, delete that directory:

.. code-block:: python

   import shutil

   shutil.rmtree("cache/smooth/1")

Step 6: recompute or drop single entries
----------------------------------------

Sometimes one result is wrong, for example because an input file was fixed.
:meth:`~stashed.CachedFunction.refresh` always runs the function and replaces
only that entry:

.. code-block:: python

   smooth.refresh(signal)  # runs the body, replaces the entry for these arguments

:meth:`~stashed.CachedFunction.invalidate` deletes one entry without running
anything, and :meth:`~stashed.CachedFunction.clear` deletes every entry of the
current version:

.. code-block:: python

   smooth(signal, width=9)             # miss: a second version 2 entry
   smooth.invalidate(signal, width=9)  # True: removed
   smooth.invalidate(signal, width=9)  # False: already gone
   smooth.clear()                      # empties cache/smooth/2

``clear()`` only removes files named like entries (a 64-character digest plus
the backend's suffix). Notes or other files you keep in the directory survive.

Writes are atomic: the result goes to a temporary file that replaces the entry
in one step. If the function raises during ``refresh()``, the old entry stays
as it was.

Step 7: recover from a damaged entry
------------------------------------

A cache hit is only taken when the stored file checks out. Simulate a broken
file by overwriting an entry:

.. code-block:: python

   smooth(signal)
   smooth.path(signal).write_bytes(b"garbage")

   smooth(signal)
   # StorageFormatError: cache/smooth/2/<digest>.zip: unreadable pickle ZIP
   # entry: File is not a zip file

``stashed`` raises instead of quietly recomputing, so an expensive run never
starts by surprise and you see that something touched the cache. Decide what to
do, then either recompute in place with ``smooth.refresh(signal)`` or remove the
file with ``smooth.invalidate(signal)`` and call again. :doc:`/user_guide/errors`
lists every error and what triggers it.

Step 8: inputs that can't be hashed
-----------------------------------

``stashed`` hashes arguments before running anything, so unsupported inputs fail
fast and name the offending value:

.. code-block:: python

   smooth(np.array([1, "a"], dtype=object))
   # ValueTypeError: signal: unsupported array dtype object

   smooth([1.0, None, object()])
   # ValueTypeError: signal[2]: unsupported value type object

The path in the message (``signal[2]``) points into nested lists, dicts, and
dataclasses. Convert such values to supported types, such as numeric arrays,
strings, or a dataclass of them, before calling.

Two rules to remember
---------------------

- **One directory per computation.** Two functions with the same ``directory``
  and ``version`` share entries: an equivalent call to one returns the other's
  result, and ``clear()`` on one empties both. The same applies to default
  directories when two notebooks both define ``__main__.smooth``.
- **Concurrent runs may repeat work.** If two processes miss the same entry at
  once, both run the function and the last one to finish writes the file. The
  file is always complete.

Next, :doc:`results` covers results richer than a single array.
