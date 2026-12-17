Public API
==========

.. module:: stashed

Caching
-------

.. autofunction:: stashed.cache

.. autoclass:: stashed.CachedFunction
   :members: __call__, refresh, exists, path, invalidate, cache_info, clear

.. autoclass:: stashed.CacheInfo

Storage backends
----------------

.. autoclass:: stashed.Backend
   :members: suffix, validate_result, write_entry, read_entry

.. autoclass:: stashed.HDF5Backend

.. autoclass:: stashed.PickleZipBackend

Exceptions
----------

.. autoexception:: stashed.StashedError

.. autoexception:: stashed.ValueTypeError

.. autoexception:: stashed.StorageFormatError

.. autoexception:: stashed.DigestMismatchError

.. autoexception:: stashed.CacheFileNotFoundError
