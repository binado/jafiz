User guide
==========

- :doc:`caching`: decorator forms, configuration options, management methods,
  target rules, and static typing.
- :doc:`values`: supported inputs and outputs, strict type rules, arrays,
  dataclasses, and argument hashing.
- :doc:`storage`: cache directory layout, PickleZip and HDF5 formats, atomic
  writes, integrity checks, and invalidation.
- :doc:`jax`: optional JAX array and typed PRNG key support.
- :doc:`errors`: exception hierarchy, error paths, and failure safety.
- :doc:`migration`: upgrading from ``jafiz`` 0.4 or migrating from thunk.

.. toctree::
   :hidden:
   :maxdepth: 1

   caching
   values
   storage
   jax
   errors
   migration
