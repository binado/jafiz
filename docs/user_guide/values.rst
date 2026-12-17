Supported values and hashing
============================

``stashed`` hashes runtime arguments without evaluating type annotations.
The output rules here describe the optional HDF5 backend.
:class:`stashed.PickleZipBackend` accepts picklable results and uses the
same argument hashing rules.

Argument binding and equivalence
--------------------------------

On every call, ``stashed`` binds ``(*args, **kwargs)`` once with
``inspect.signature(f).bind(*args, **kwargs)`` and applies defaults with
``bound.apply_defaults()``. Any parameter listed in ``ignore`` is removed from
the bound mapping. The length-framed SHA-256 digest covers the remaining
arguments in signature order. The directory and version are not hashed.

As a result, equivalent calls share a single cache entry:

.. code-block:: python

   @stashed.cache
   def power_law(x: float, exponent: float = 2.0) -> float:
       return x**exponent


   # All three map to the same digest and cache file:
   power_law(3.0)
   power_law(x=3.0)
   power_law(3.0, 2.0)

Variadic ``*args`` are hashed as a tuple and variadic ``**kwargs`` as a
``dict[str, ...]`` with insertion order preserved, so ``f(a=1, b=2)`` and
``f(b=2, a=1)`` produce distinct entries when bound into ``**kwargs``.

Supported runtime values
------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Runtime value
     - Input hashing
     - HDF5 output storage
   * - ``None``
     - Yes
     - Yes (``None`` is a valid cached result)
   * - ``bool``, ``int``, ``float``, ``str``
     - Yes (strict types; ``True``, ``1``, and ``1.0`` stay distinct)
     - Yes (arbitrary-precision ``int``, non-finite ``float``, strict UTF-8 ``str``)
   * - ``list``, ``tuple``
     - Yes (type and element order preserved)
     - Yes
   * - ``dict[str, ...]``
     - Yes (exact ``str`` keys, insertion order preserved)
     - Yes (indexed HDF5 children allow arbitrary string keys)
   * - Dataclass instances
     - Yes (module, qualname, and fields)
     - Unsupported (:exc:`~stashed.ValueTypeError`)
   * - NumPy numeric and boolean scalars (``biufc``)
     - Yes (distinct from Python scalars and zero-dimensional arrays)
     - Yes (scalar dtype preserved)
   * - NumPy ``ndarray`` (``biufcUS`` dtypes)
     - Yes (layout and endianness normalized)
     - Yes
   * - JAX arrays and typed PRNG keys
     - Yes (optional ``stashed[jax]``)
     - Yes

Strict type rules
-----------------

Type handling is intentionally exact so values with different Python semantics
never alias each other:

- **No scalar coercion.** ``True``, ``1``, and ``1.0`` produce three different
  digests and restore with their exact original Python types.
- **No container coercion.** ``[1, 2]`` and ``(1, 2)`` stay distinct, and
  dictionary insertion order is part of both the hash and the stored order.
- **No subclass coercion.** Subclasses of built-ins or arrays—such as
  ``enum.IntEnum`` or ``numpy.ma.MaskedArray``—are rejected with
  :exc:`~stashed.ValueTypeError`.
- **Floating-point edge cases.** ``0.0`` and ``-0.0`` have distinct hashes and
  preserve their sign on round-trip. All Python ``float`` NaN bit patterns (including
  ``float("-nan")``) canonicalize to a single hash value and restore as
  ``float`` ``NaN``. ``math.inf`` and ``-math.inf`` round-trip cleanly.
- **Strings.** Python ``str`` values and dictionary keys must be valid UTF-8;
  lone surrogates (such as ``"\ud800"``) raise :exc:`~stashed.ValueTypeError`.
  Arbitrary valid UTF-8 strings—including ``""``, ``"a/b"``, ``"."``, ``".."``,
  newlines, and NUL bytes—are supported as dictionary keys.

NumPy scalars and arrays
------------------------

NumPy reductions such as ``x.mean()`` can return a scalar directly. For
example, this function returns an ``np.float32`` both on a miss and on a hit.

.. code-block:: python

   import numpy as np
   import stashed


   @stashed.cache
   def average(x):
       return x.mean()


   x = np.arange(10, dtype=np.float32)
   average(x)
   assert type(average(x)) is np.float32

Boolean, signed and unsigned integer, floating-point, and complex NumPy
scalars are supported as inputs and outputs. The keys for ``1.0``,
``np.float64(1)``, ``np.float32(1)``, and ``np.array(1.0)`` are all distinct.

``stashed`` supports exact ``numpy.ndarray`` values with dtype kinds in
``biufcUS``:

- booleans (``b``),
- signed and unsigned integers (``i``, ``u``),
- floating-point numbers (``f``),
- complex numbers (``c``),
- fixed-width Unicode strings (``U``), and
- fixed-width byte strings (``S``).

Unsupported dtypes—such as ``object``, ``datetime64``, ``timedelta64``, or
structured/void dtypes—raise :exc:`~stashed.ValueTypeError`.

When hashing NumPy arrays, ``stashed`` normalizes memory layout (C-contiguous,
Fortran-contiguous, and strided views) and byte order (little- vs big-endian)
into a canonical little-endian C-order byte stream tagged with dtype and shape:

- ``arr``, ``np.asfortranarray(arr)``, ``arr.astype(">i4")``, and a strided
  slice with identical values, dtype, and shape all share the same cache entry.
- Changing any element, dtype, or shape produces a different digest.
- Zero-dimensional arrays (``np.array(5.0)``) remain distinct from Python
  scalars (``5.0``), and empty arrays of different shapes (such as ``(0, 3)``
  vs ``(3, 0)``) remain distinct.

Hashing runs on every call and is linear in input size, so mutating a NumPy
array in place immediately produces a cache miss on the next call.

Dataclass inputs
----------------

Instances of ``@dataclass`` classes are supported as inputs (including nested
dataclasses and ``init=False`` derived fields computed in ``__post_init__``):

.. code-block:: python

   from dataclasses import dataclass
   import numpy as np
   import stashed


   @dataclass(frozen=True)
   class GridConfig:
       bins: int
       bounds: tuple[float, float]


   @stashed.cache
   def histogram(samples: np.ndarray, cfg: GridConfig) -> tuple[np.ndarray, np.ndarray]:
       return np.histogram(samples, bins=cfg.bins, range=cfg.bounds)

A dataclass input is hashed by its class ``__module__``, class ``__qualname__``,
and each field's name and value in ``dataclasses.fields(...)`` order:

- Two distinct dataclass types with identical field names and values produce
  different digests.
- Unset ``init=False`` fields raise :exc:`~stashed.ValueTypeError` with the
  offending field path (for example ``cfg.derived: unset dataclass field``).
- Passing a dataclass *class* itself (rather than an instance) raises
  :exc:`~stashed.ValueTypeError`.
- The default PickleZip backend accepts picklable dataclass results. Keep
  the class importable under the same name. HDF5 rejects dataclass results
  with :exc:`~stashed.ValueTypeError`.

Container framing, DAGs, and cycles
-----------------------------------

Every scalar, array, string, container, and dataclass is length-framed and
explicitly tagged before feeding SHA-256, preventing structural boundary
collisions such as ``[[1, 2], [3]]`` vs ``[[1], [2, 3]]`` or ``{"ab": "c"}`` vs
``{"a": "bc"}``.

Shared non-cyclic references (a DAG, such as ``[shared, shared]``) are hashed
by value and match structurally identical copies (``[[1, 2], [1, 2]]``).
Reference cycles in lists, tuples, dictionaries, or dataclasses are detected
and rejected with :exc:`~stashed.ValueTypeError` naming the cyclic path.
