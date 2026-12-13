Installation
============

Install ``thunk`` from PyPI with ``uv`` or ``pip``:

.. code-block:: console

   $ uv add thunk
   # or
   $ pip install thunk

``thunk`` requires Python 3.12 or newer and installs ``h5py`` and ``numpy``
automatically.

Optional JAX support
--------------------

To cache ``jax.Array`` values and typed JAX PRNG keys (requires JAX 0.11.2 or
newer), install the ``jax`` extra:

.. code-block:: console

   $ uv add 'thunk[jax]'
   # or
   $ pip install 'thunk[jax]'

For GPU or TPU support, install the matching JAX build from the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_.
Importing ``thunk`` or caching NumPy-only functions never imports JAX.

Building the documentation
--------------------------

The documentation is built with Sphinx from the ``docs`` dependency group:

.. code-block:: console

   $ uv sync --group docs
   $ just docs build   # warnings are errors
   $ just docs open    # build and open in a browser
