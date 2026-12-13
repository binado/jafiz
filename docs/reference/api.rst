Public API
==========

.. module:: thunk

Caching
-------

.. autofunction:: thunk.cache

.. autoclass:: thunk.CachedFunction
   :members: __call__, refresh, exists, path, invalidate, cache_info, clear

.. autoclass:: thunk.CacheInfo

Exceptions
----------

.. autoexception:: thunk.ThunkError

.. autoexception:: thunk.ValueTypeError

.. autoexception:: thunk.StorageFormatError

.. autoexception:: thunk.DigestMismatchError
