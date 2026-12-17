Quickstart
==========

This page walks through decorating an expensive function, reusing cached
results across Python sessions, and managing cache entries explicitly.

Use a trusted cache directory. The default backend loads pickles, which
can execute code. See :doc:`/user_guide/storage` for backend options.

Caching a function
------------------

Decorate any deterministic synchronous Python function with
:func:`stashed.cache`:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import stashed


   # Cell 1
   @stashed.cache
   def mean_spectrum(signal, *, window=1024):
       frames = signal.reshape(-1, window)
       power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
       return np.fft.rfftfreq(window), power.mean(axis=0)


   # Cell 2
   signal = np.random.default_rng(42).normal(size=2**20)
   frequency, power = mean_spectrum(signal)

   # Cell 3
   plt.plot(frequency, power, color="steelblue")

On the first call, ``mean_spectrum`` runs and writes the returned arrays to a
single ZIP file:

.. code-block:: text

   .stashed/__main__.mean_spectrum/1/<call-sha256>.zip

Restart the kernel or Python process and run the same call again: ``stashed``
hashes the bound arguments, verifies the stored file, and returns the saved
``(frequency, power)`` tuple without re-running the FFT.

Passing ``window=512`` creates a separate entry. Equivalent calls—such as
``mean_spectrum(signal)`` and ``mean_spectrum(signal, window=1024)``—map to the
same entry. Removing ``@stashed.cache`` leaves an ordinary Python function.

Configuring and managing entries
--------------------------------

Configure the cache directory, computation version, and non-semantic parameters with
keyword arguments on :func:`stashed.cache`:

.. code-block:: python

   @stashed.cache(directory="results/simulate", version="2", ignore=("workers", "verbose"))
   def simulate(x, *, seed=42, workers=4, verbose=False):
       if verbose:
           print(f"running on {workers} workers")
       rng = np.random.default_rng(seed)
       return x + rng.normal(size=x.shape)

The decorated object is a :class:`stashed.CachedFunction` with explicit
management methods:

.. code-block:: python

   x = np.linspace(0.0, 1.0, 1024)

   result = simulate(x, verbose=True)       # compute on miss, load on hit
   present = simulate.exists(x)             # True (checks for a regular file)
   location = simulate.path(x)              # Path("results/.../2/<digest>.zip")
   result = simulate.refresh(x)             # recompute and atomically replace
   info = simulate.cache_info()             # info.entries and info.size_bytes

Because ``workers`` and ``verbose`` are listed in ``ignore``, calling
``simulate(x, workers=1, verbose=False)`` hits the entry written with
``workers=4, verbose=True``.

To remove one result without running the function, use
``simulate.invalidate(x)``. It returns ``True`` if it removed a file and
``False`` if the file was already absent. Use ``simulate.clear()`` to remove
all entries for version ``"2"``.

Explicit invalidation
---------------------

``stashed`` does not hash source code or track external dependencies. Whenever
you change the algorithm inside a cached function, bump ``version``:

.. code-block:: python

   @stashed.cache(directory="results/simulate", version="3", ignore=("workers", "verbose"))
   def simulate(x, *, seed=42, workers=4, verbose=False): ...

Add ``.stashed/`` (or your chosen cache directory) to ``.gitignore`` so local
caches stay out of version control.

Next steps
----------

- :doc:`/tutorials/iterating` grows this example over several sessions,
  including version bumps and recovery from damaged entries.
- :doc:`/tutorials/results` covers named tuples, dataclasses, and choosing a
  storage backend.
- :doc:`/user_guide/caching` covers all decorator forms, target rules, and
  static typing.
- :doc:`/user_guide/values` details every supported input and output type and
  how hashing works.
- :doc:`/user_guide/storage` explains the directory layout, storage backends,
  atomic writes, and integrity checks.
- :doc:`/user_guide/jax` explains caching ``jax.Array`` values and typed PRNG
  keys.
