stashed
=======

``stashed`` provides persistent disk memoization for scientific Python functions.
Decorate a deterministic function with :func:`stashed.cache` to hash bound
runtime arguments with length-framed SHA-256. Each result is stored in
``<directory>/<version>/<digest>.zip``, where ``directory`` defaults to
``.stashed/<module>.<qualname>``.

Restart a notebook kernel, tweak downstream analysis or plotting code, and run
everything again to load the saved arrays from disk instead of recomputing
them:

.. code-block:: python

   import numpy as np
   import stashed


   @stashed.cache
   def mean_spectrum(signal, *, window=1024):
       frames = signal.reshape(-1, window)
       power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
       return np.fft.rfftfreq(window), power.mean(axis=0)


   signal = np.random.default_rng(42).normal(size=2**20)
   frequency, power = mean_spectrum(signal)

``stashed`` inspects runtime values rather than type annotations and keeps
NumPy-only workflows free of JAX imports. Optional JAX support persists
``jax.Array`` values and typed PRNG keys.

.. warning::

   Use a trusted cache directory. The default PickleZip backend loads Python
   pickles, which can execute code. For HDF5 storage or existing ``.h5``
   entries, install ``stashed[hdf5]`` and select :class:`stashed.HDF5Backend`.
   See :doc:`user_guide/storage`.

.. note::

   **Contract:** For a deterministic function in a given cache directory and
   version, equivalent calls reuse a successfully stored result across Python
   sessions. Cache hits skip the function body and all side effects—keep
   plotting, logging that must run every time, and file exports outside the
   cached function.

Where to start
--------------

- :doc:`getting_started/index`: install ``stashed`` and run your first cached
  computation.
- :doc:`tutorials/index`: follow a cached analysis step by step, from repeated
  runs and version bumps to structured results and storage backends.
- :doc:`user_guide/index`: look up how caching, value hashing, storage backends,
  optional JAX integration, error handling, and migration from older releases
  work.
- :doc:`reference/index`: browse the public API reference.
- :doc:`development`: set up a development environment and run the checks.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started/index
   tutorials/index
   user_guide/index
   reference/index
   development
