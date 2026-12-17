Caching functions
=================

:func:`stashed.cache` wraps a synchronous Python function in a typed
:class:`stashed.CachedFunction` that memoizes calls to disk.

Decorator and wrapping forms
----------------------------

Three equivalent calling styles are supported:

.. code-block:: python

   import stashed


   # 1. Bare decorator (directory=".stashed/<module>.<qualname>", version="1", ignore=())
   @stashed.cache
   def bare(x: int) -> int:
       return x * 2


   # 2. Configured decorator (also works with empty parentheses @stashed.cache())
   @stashed.cache(directory="results/simulate", version="2", ignore=("workers", "verbose"))
   def simulate(x: float, *, seed: int = 42, workers: int = 4, verbose: bool = False) -> float:
       return x + seed


   # 3. Wrapping an existing function
   def plain(x: int) -> int:
       return x + 1


   cached_plain = stashed.cache(plain, directory="results/plain", version="1")

Calling ``stashed.cache(...)`` without a function returns a reusable decorator
that can be applied to multiple functions. Leave ``directory`` out so each
function gets its own default directory:

.. code-block:: python

   project_cache = stashed.cache(version="2", ignore=("debug",))


   @project_cache
   def step_one(x: int, *, debug: bool = False) -> int:
       return x + 1


   @project_cache
   def step_two(x: int, *, debug: bool = False) -> int:
       return x * 2

Any iterable passed to ``ignore`` (including a generator) is normalized once
when the decorator is created, so the configured decorator can be reused safely.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Option
     - Default
     - Meaning
   * - ``directory``
     - ``.stashed/<module>.<qualname>``
     - Directory for one computation (``str`` or ``os.PathLike[str]``).
       Entries live in ``<directory>/<version>/``. Functions sharing a
       directory and version share entries. Must be non-empty and free of NUL
       bytes.
   * - ``version``
     - ``"1"``
     - Explicit computation revision (exact ``str``). Must be a single safe
       path component matching ``[A-Za-z0-9_][A-Za-z0-9._-]*``.
   * - ``ignore``
     - ``()``
     - Iterable of parameter names (exact ``str``) excluded from the cache key.
       Passing a bare ``str`` or ``bytes`` raises ``TypeError``.
   * - ``backend``
     - ``PickleZipBackend()``
     - Result storage instance. See :doc:`storage` for PickleZip and custom backends.

Every name in ``ignore`` must exist in the wrapped function's signature, or
decoration fails immediately with ``ValueError``. Ignored arguments are still
checked against the signature on every call and forwarded unchanged to the
wrapped function on cache misses. Variadic ``*args`` and ``**kwargs``
parameters can be ignored as whole parameters by passing their names in
``ignore``.

Management methods
------------------

Every :class:`stashed.CachedFunction` supports the following operations.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Operation
     - Behavior
   * - ``f(*args, **kwargs)``
     - Bind and hash arguments, verify and load an existing entry on a hit, or
       compute and atomically publish on a miss.
   * - :meth:`~stashed.CachedFunction.refresh`
     - Always execute the wrapped function and atomically replace only the
       entry for those arguments on success.
   * - :meth:`~stashed.CachedFunction.exists`
     - Check whether a regular file exists at the entry path without reading,
       validating, creating directories, or running the function.
   * - :meth:`~stashed.CachedFunction.path`
     - Compute the entry ``pathlib.Path`` without touching the filesystem or
       running the function.
   * - :meth:`~stashed.CachedFunction.invalidate`
     - Remove a single entry using the same argument binding, defaults, and
       ignored parameters as a call. Even a corrupt file can be removed.
   * - :meth:`~stashed.CachedFunction.cache_info`
     - Return a :class:`stashed.CacheInfo` snapshot with the number of regular
       entry files (``entries``) and their total size (``size_bytes``) for this
       version. This scans filenames and metadata without loading results.
   * - :meth:`~stashed.CachedFunction.clear`
     - Delete entries for the current function, version and backend suffix.

Control names never collide with wrapped parameters
---------------------------------------------------

All call-taking methods on :class:`stashed.CachedFunction` accept ``self``
positionally only (``def __call__(self, /, *args, **kwargs)``). Cache controls
therefore never consume keyword arguments meant for the wrapped function, even
if the wrapped function defines parameters named ``self``, ``directory``,
``version``, ``ignore``, ``refresh``, ``exists``, ``path``, ``invalidate``,
``cache_info``, or ``clear``.

.. code-block:: python

   @stashed.cache
   def fetch(path: str, *, refresh: bool = False, version: str = "a") -> dict[str, object]:
       return {"path": path, "refresh": refresh, "version": version}


   fetch(path="data.csv", refresh=True, version="b")
   fetch.refresh(path="data.csv", refresh=True, version="b")
   fetch.exists(path="data.csv", refresh=True, version="b")

Supported targets
-----------------

``stashed.cache`` accepts synchronous Python functions with inspectable
signatures and safe, stable ``__module__`` and ``__qualname__`` attributes.
Wrapped synchronous functions—such as ``@jax.jit`` functions or decorators
using ``functools.wraps``—are supported as long as ``inspect.unwrap`` reaches a
synchronous Python function.

The following targets are rejected at decoration time:

- lambda functions (``ValueError``);
- generator functions, ``async def`` coroutines, and async generators
  (``TypeError``);
- classes, callable instances (objects defining ``__call__``), bound methods,
  built-in callables, and ``functools.partial`` objects (``TypeError``);
- functions already wrapped as a :class:`stashed.CachedFunction` (``TypeError``);
- functions whose ``__module__`` or ``__qualname__`` is missing or contains
  unsafe path characters (``ValueError``).

Static typing and metadata
--------------------------

``stashed`` ships a ``py.typed`` marker and types :class:`stashed.CachedFunction`
as ``CachedFunction[P, R]``. Static type checkers preserve the wrapped
function's parameter specification and return type across calls and management
methods.

- ``f(*args, **kwargs)`` and ``f.refresh(*args, **kwargs)`` return ``R``.
- ``f.exists(*args, **kwargs)`` returns ``bool``.
- ``f.path(*args, **kwargs)`` returns ``pathlib.Path``.
- ``f.invalidate(*args, **kwargs)`` returns ``bool`` (whether a file was removed).
- ``f.cache_info()`` returns :class:`stashed.CacheInfo`.
- ``f.clear()`` returns ``None``.

``CachedFunction`` copies ``__wrapped__``, ``__name__``, ``__qualname__``,
``__module__``, and ``__doc__`` via ``functools.update_wrapper``, so
``inspect.signature(f)`` reflects the wrapped function's parameters. ``stashed``
never evaluates type annotations (including deferred PEP 649 annotations on
Python 3.14) and never inspects function bodies.
