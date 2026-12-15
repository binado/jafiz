Installation
============

Install ``thunk`` from PyPI with ``uv`` or ``pip``:

.. code-block:: console

   $ uv add thunk
   # or
   $ pip install thunk

``thunk`` requires Python 3.12 or newer and installs NumPy automatically.
The default PickleZip backend uses the Python standard library.

Optional HDF5 support
---------------------

To use :class:`thunk.HDF5Backend` or read existing ``.h5`` entries, install
the ``hdf5`` extra and select the backend in your decorator.

.. code-block:: console

   $ uv add 'thunk[hdf5]'
   # or
   $ pip install 'thunk[hdf5]'

.. code-block:: python

   import thunk


   @thunk.cache(backend=thunk.HDF5Backend())
   def square(x):
       return x * x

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
