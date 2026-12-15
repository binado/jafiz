Public API
==========

.. module:: jafiz

Caching
-------

.. autofunction:: jafiz.cache

.. autoclass:: jafiz.CachedFunction
   :members: __call__, refresh, exists, path, invalidate, cache_info, clear

.. autoclass:: jafiz.CacheInfo

Storage backends
----------------

.. autoclass:: jafiz.Backend
   :members: suffix, validate_result, write_entry, read_entry

.. autoclass:: jafiz.HDF5Backend

.. autoclass:: jafiz.PickleZipBackend

Exceptions
----------

.. autoexception:: jafiz.JafizError

.. autoexception:: jafiz.ValueTypeError

.. autoexception:: jafiz.StorageFormatError

.. autoexception:: jafiz.DigestMismatchError

.. autoexception:: jafiz.CacheFileNotFoundError
