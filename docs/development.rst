Development
===========

This page is for working on ``stashed`` itself.

Setup
-----

Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`_ and
`Just <https://just.systems/man/en/packages.html>`_, clone the repository, and
run:

.. code-block:: console

   $ just setup           # uv sync --all-groups
   $ uv run prek install  # run the hooks on every commit

Without Just, run ``uv sync --all-groups`` directly. The ``dev`` dependency
group includes the optional ``h5py`` and ``jax`` packages, so the full test
suite runs locally.

Everyday commands
-----------------

.. code-block:: console

   $ just fmt         # uv run ruff check --fix . && uv run ruff format .
   $ just lint        # uv run ruff check .
   $ just typecheck   # uv run ty check
   $ just test        # uv run pytest; pass pytest arguments after it
   $ just hooks       # uv run prek run --all-files
   $ just check       # lint, format check, types, tests, build, lockfile check

Run ``just check`` before committing. To run a subset of tests, pass pytest
arguments, for example ``just test tests/test_cache.py -k refresh``.

The hooks in ``prek.toml`` check YAML, trailing whitespace, and final newlines,
and run ``ruff``, ``ty``, and ``uv lock --check``. After changing dependencies
in ``pyproject.toml``, run ``uv lock`` so the lockfile stays in sync.

Building the documentation
--------------------------

The documentation is built with Sphinx from the ``docs`` dependency group:

.. code-block:: console

   $ uv sync --group docs
   $ just docs build   # warnings are errors
   $ just docs open    # build and open in a browser

Continuous integration
----------------------

GitHub Actions runs the same checks on every pull request: lint, formatting,
and types; tests on Python 3.12, 3.13, and 3.14, both without JAX and with JAX
on CPU; a documentation build; and a package build. The tests without JAX also
assert that JAX is not installed, which keeps NumPy-only code paths free of JAX
imports.

Conventions
-----------

``AGENTS.md`` in the repository root describes the module layout and the
coding conventions. In short:

- Commit messages follow Conventional Commits (``feat(scope): ...``,
  ``fix: ...``). Work on a branch, never on ``main``.
- Add a regression test with every fix. Shared test helpers live in
  ``tests/helper_funcs.py``.
- Runtime errors subclass :exc:`stashed.StashedError`. Misuse at decoration
  time and argument binding errors raise standard ``TypeError`` or
  ``ValueError``.
- Never use ``pickle`` for argument hashing, and keep the default import path
  free of ``h5py`` and ``jax`` imports.
