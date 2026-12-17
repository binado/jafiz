JAX arrays and random keys
==========================

``stashed`` provides optional, runtime-detected persistence for ``jax.Array``
values and typed JAX PRNG keys, including inside nested containers and
dataclass inputs. The result guarantees below apply to the optional HDF5
backend. :class:`stashed.PickleZipBackend` uses JAX's own pickle support,
which can narrow 64-bit results when X64 is disabled.

Install the optional extra (requires JAX 0.11.2 or newer):

.. code-block:: console

   $ uv add 'stashed[jax]'
   # or
   $ pip install 'stashed[jax]'

Importing ``stashed`` or caching NumPy-only functions **never imports JAX**.
``stashed`` checks ``sys.modules.get("jax")`` before inspecting values for
``jax.Array``, so JAX is only touched once your code has already imported it.

Caching JAX functions
---------------------

Place :func:`stashed.cache` outside ``@jax.jit`` (or pass ``jax.jit(fn)`` to
``stashed.cache``) so caching runs on concrete arrays outside tracing:

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import stashed


   @stashed.cache
   @jax.jit
   def simulate(x: jax.Array, key: jax.Array, *, scale: float = 0.1) -> jax.Array:
       return x + scale * jax.random.normal(key, x.shape, dtype=x.dtype)


   x = jnp.zeros((100, 3), dtype=jnp.float32)
   key = jax.random.key(42, impl="threefry2x32")
   result = simulate(x, key, scale=0.2)

Never call a cached function *inside* a ``jax.jit``, ``jax.vmap``, or
``jax.grad`` transformation: traced arguments are rejected with
:exc:`~stashed.ValueTypeError`.

Supported numeric dtypes and X64
--------------------------------

Supported numeric ``jax.Array`` dtypes are:

- ``bool``
- ``int8``, ``int16``, ``int32``, ``int64``
- ``uint8``, ``uint16``, ``uint32``, ``uint64``
- ``float16``, ``float32``, ``float64``
- ``complex64``, ``complex128``

Zero-dimensional arrays, empty shapes (such as ``(0,)`` or ``(2, 0, 3)``), and
non-finite values (``NaN``, ``inf``, ``-inf``, ``-0.0``) round-trip cleanly.
Extended dtypes such as ``bfloat16`` and ``float8`` are rejected with
:exc:`~stashed.ValueTypeError`; cast to a standard dtype before caching.

Loading a cached ``int64``, ``uint64``, ``float64``, or ``complex128`` array
requires JAX 64-bit mode to be enabled:

.. code-block:: console

   $ export JAX_ENABLE_X64=1

or in Python before loading:

.. code-block:: python

   import jax

   jax.config.update("jax_enable_x64", True)

When X64 is disabled, PickleZip may restore 64-bit values at 32-bit precision.
The HDF5 backend raises :exc:`~stashed.ValueTypeError`.

Typed PRNG keys
---------------

Typed keys created with ``jax.random.key(...)`` (including batched and empty
key arrays) are supported for all built-in JAX implementations:

- ``threefry2x32``
- ``threefry4x32``
- ``philox2x32``
- ``philox4x32``
- ``rbg``
- ``unsafe_rbg``

Keys are stored as ``uint32`` key data tagged with ``jax_kind="prng_key"`` and
``jax_impl=<implementation>``. On restoration, ``stashed`` wraps the key data
using the stored implementation regardless of JAX's current default PRNG
configuration.

- Legacy ``uint32`` keys from ``jax.random.PRNGKey(...)`` are stored as
  ordinary numeric JAX arrays (``jax_kind="array"``).
- Custom PRNG implementations defined via ``jax.extend.random`` are rejected
  with :exc:`~stashed.ValueTypeError`.
- NumPy arrays, legacy ``PRNGKey`` arrays, typed keys, and keys with different
  implementations (for example ``rbg`` vs ``unsafe_rbg``) always hash
  distinctly, even when their underlying ``uint32`` bits are identical.

Rejected JAX values
-------------------

The following JAX values raise :exc:`~stashed.ValueTypeError` with the offending
argument or nested result path:

- **Weakly typed arrays** (for example ``jnp.asarray(1)``): specify an explicit
  dtype such as ``jnp.asarray(1, dtype=jnp.int32)``.
- **Tracers**: call the cached function outside ``jit`` / ``vmap`` / ``grad``.
- **Deleted or donated arrays**: pass or return a live array.
- **Non-addressable multi-process arrays**: gather the array onto the current
  process before caching.
- **Unsupported dtypes or custom PRNG implementations**: cast to a standard
  dtype or use a built-in PRNG implementation.

Host transfer and device placement
----------------------------------

- **Inputs:** Computing the argument digest synchronizes JAX inputs to the host
  (via ``jax.device_get``) on every call, including cache hits, so argument
  changes are always observed.
- **Outputs on a miss (HDF5):** Result validation runs before touching disk without
  copying arrays or transferring devices. During storage, each JAX output is
  transferred once to the host to write the HDF5 dataset and compute
  ``result_digest`` simultaneously.
- **Outputs on a hit (HDF5):** ``stashed`` reads the dataset onto the host, verifies
  ``result_digest`` without any ``jax.device_get`` round-trip, and places
  restored arrays onto JAX's default device via ``jax.device_put``. Sharding
  layouts are not persisted or restored.
- **PickleZip:** JAX's own pickling handles outputs. ``stashed`` does not
  validate them first, transfer them itself, or compute ``result_digest``.
