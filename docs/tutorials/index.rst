Tutorials
=========

The tutorials build one example step by step, so read each from the top. They
assume you have run the :doc:`/getting_started/quickstart`. Every snippet runs
with the base install (NumPy only) unless it says otherwise.

- :doc:`iterating`: grow a cached analysis over several sessions. Inspect
  entries, ignore parameters that don't change results, bump versions, and
  recover from a damaged entry.
- :doc:`results`: cache results richer than a tuple of arrays. Use named
  tuples and dataclasses, switch to the pickle-free HDF5 backend, and write a
  small backend of your own.

For JAX arrays and random keys, continue with :doc:`/user_guide/jax`.

.. toctree::
   :hidden:
   :maxdepth: 1

   iterating
   results
