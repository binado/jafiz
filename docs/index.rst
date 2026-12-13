thunk
=====

``thunk`` provides persistent disk memoization for scientific Python functions.
Decorate a deterministic function with :func:`thunk.cache` to hash bound
runtime arguments with length-framed SHA-256 and store results in single-entry
HDF5 files under ``<directory>/<module>.<qualname>/<version>/<digest>.h5``.

Restart a notebook kernel, tweak downstream analysis or plotting code, and run
everything again to load the saved arrays from disk instead of recomputing
them:

.. code-block:: python

   import numpy as np
   import thunk


   @thunk.cache
   def mean_spectrum(signal, *, window=1024):
       frames = signal.reshape(-1, window)
       power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
       return np.fft.rfftfreq(window), power.mean(axis=0)


   signal = np.random.default_rng(42).normal(size=2**20)
   frequency, power = mean_spectrum(signal)

``thunk`` inspects runtime values rather than type annotations, never uses
``pickle``, never imports classes from disk, and keeps NumPy-only workflows
free of JAX imports. Optional JAX support persists ``jax.Array`` values and
typed PRNG keys seamlessly.

.. note::

   **Contract:** For a deterministic function in a given cache directory and
   version, equivalent calls reuse a successfully stored result across Python
   sessions. Cache hits skip the function body and all side effects—keep
   plotting, logging that must run every time, and file exports outside the
   cached function.

Where to start
--------------

- :doc:`getting_started/index`: install ``thunk`` and run your first cached
  computation.
- :doc:`user_guide/index`: learn how caching, value hashing, HDF5 storage,
  optional JAX integration, error handling, and migration from 0.2.x work.
- :doc:`reference/index`: browse the public API reference.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started/index
   user_guide/index
   reference/index
