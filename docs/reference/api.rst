Public API
==========

.. module:: thunk

Caching
-------

.. autofunction:: thunk.cache

.. autoclass:: thunk.CachedFunction
   :members: __call__, refresh, exists, path, invalidate, cache_info, clear

.. autoclass:: thunk.CacheInfo

Storage backends
----------------

.. autoclass:: thunk.Backend
   :members: suffix, validate_result, write_entry, read_entry

.. autoclass:: thunk.HDF5Backend

.. autoclass:: thunk.PickleZipBackend

Exceptions
----------

.. autoexception:: thunk.ThunkError

.. autoexception:: thunk.ValueTypeError

.. autoexception:: thunk.StorageFormatError

.. autoexception:: thunk.DigestMismatchError

.. autoexception:: thunk.CacheFileNotFoundError
