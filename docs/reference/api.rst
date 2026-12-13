Public API
==========

.. module:: thunk

Caching
-------

.. autofunction:: thunk.cache

.. autoclass:: thunk.CachedFunction
   :members: __call__, refresh, exists, path, clear

Exceptions
----------

.. autoexception:: thunk.ThunkError

.. autoexception:: thunk.ValueTypeError

.. autoexception:: thunk.StorageFormatError

.. autoexception:: thunk.DigestMismatchError
