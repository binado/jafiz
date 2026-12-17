"""Persistent disk memoization decorator and CachedFunction wrapper."""

import functools
import inspect
import os
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol, overload

from ._backend import DEFAULT_BACKEND, Backend
from ._entries import CacheEntry, CacheInfo, CacheNamespace

__all__ = ["cache", "CachedFunction"]

type PathLike = str | os.PathLike[str]

_SAFE_VERSION = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
_DEFAULT_ROOT = Path(".stashed")


def _validate_directory(directory: PathLike) -> Path:
    try:
        raw = os.fspath(directory)
    except TypeError as exc:
        raise TypeError("directory must be a string or path-like object") from exc
    if not isinstance(raw, str):
        raise TypeError("directory must be a string or path-like object")
    if not raw or "\x00" in raw:
        raise ValueError(f"invalid cache directory: {directory!r}")
    return Path(raw)


def _validate_version(version: str) -> str:
    if type(version) is not str:
        raise TypeError(f"version must be a str, got {type(version).__name__}")
    if not _SAFE_VERSION.fullmatch(version):
        raise ValueError(
            f"version must be a single safe path component, got {version!r}"
        )
    return version


def _normalize_ignore(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise TypeError("ignore must be an iterable of parameter names, not a string")
    names: list[str] = []
    for item in ignore:
        if type(item) is not str:
            raise TypeError(
                f"ignored parameter name must be a str, got {type(item).__name__}"
            )
        names.append(item)
    return tuple(names)


def _build_namespace(function: Any) -> str:
    module = getattr(function, "__module__", None)
    qualname = getattr(function, "__qualname__", None)
    if not isinstance(module, str) or not module:
        raise ValueError("cached function must have a stable __module__")
    if not isinstance(qualname, str) or not qualname:
        raise ValueError("cached function must have a stable __qualname__")
    if getattr(function, "__name__", None) == "<lambda>":
        raise ValueError("stashed.cache does not support lambda functions")
    if not all(part.isidentifier() for part in module.split(".")):
        raise ValueError(f"unsafe or unstable function __module__: {module!r}")
    qual_parts = qualname.split(".")
    if "<lambda>" in qual_parts:
        raise ValueError("stashed.cache does not support lambda functions")
    if not all(part == "<locals>" or part.isidentifier() for part in qual_parts):
        raise ValueError(f"unsafe or unstable function __qualname__: {qualname!r}")
    namespace = f"{module}.{qualname}"
    if (
        namespace in (".", "..")
        or "/" in namespace
        or "\\" in namespace
        or "\x00" in namespace
        or Path(namespace).parts != (namespace,)
    ):
        raise ValueError(f"unsafe function namespace: {namespace!r}")
    return namespace


def _validate_target(function: Any) -> tuple[inspect.Signature, str]:
    if not callable(function):
        raise TypeError(
            f"stashed.cache expects a callable, got {type(function).__name__}"
        )
    if isinstance(function, type):
        raise TypeError("stashed.cache does not support classes")
    if isinstance(function, CachedFunction):
        raise TypeError("stashed.cache target is already a CachedFunction")
    if inspect.ismethod(function):
        raise TypeError("stashed.cache does not support bound methods")
    if inspect.isbuiltin(function):
        raise TypeError("stashed.cache does not support built-in callables")
    if not inspect.isroutine(function):
        raise TypeError(
            "stashed.cache requires a synchronous Python function, "
            f"got {type(function).__name__}"
        )
    unwrapped = inspect.unwrap(function)
    if not inspect.isfunction(unwrapped):
        raise TypeError(
            "stashed.cache requires a synchronous Python function, "
            f"got {type(function).__name__}"
        )
    for target in (function, unwrapped):
        if inspect.iscoroutinefunction(target):
            raise TypeError("stashed.cache does not support async functions")
        if inspect.isgeneratorfunction(target):
            raise TypeError("stashed.cache does not support generator functions")
        if inspect.isasyncgenfunction(target):
            raise TypeError("stashed.cache does not support async generator functions")
    try:
        if sys.version_info >= (3, 14):
            from annotationlib import Format

            signature = inspect.signature(function, annotation_format=Format.STRING)
        else:
            signature = inspect.signature(function)
    except (ValueError, TypeError) as exc:
        raise TypeError(f"cannot inspect signature: {exc}") from exc
    namespace = _build_namespace(function)
    return signature, namespace


class CachedFunction[**P, R]:
    """A synchronous Python function wrapped with persistent disk memoization.

    Instances are created by :func:`stashed.cache` and preserve ``__wrapped__``
    along with standard function metadata (``__name__``, ``__qualname__``,
    ``__module__``, and ``__doc__``). Calling the wrapper loads and verifies an
    existing cache entry or computes and atomically publishes one on a
    miss.

    Cache controls never consume keyword arguments belonging to the wrapped
    function, even if the wrapped function defines parameters named ``self``,
    ``directory``, ``version``, ``ignore``, ``refresh``, ``exists``, ``path``,
    ``invalidate``, ``cache_info``, or ``clear``.

    Attributes
    ----------
    __wrapped__ : Callable[P, R]
        The original unwrapped function.
    __name__ : str
        Name copied from the wrapped function.
    __qualname__ : str
        Qualified name copied from the wrapped function.
    __module__ : str
        Module name copied from the wrapped function.
    __doc__ : str or None
        Docstring copied from the wrapped function.
    """

    __wrapped__: Callable[P, R]
    __name__: str
    __qualname__: str
    __module__: str
    __doc__: str | None

    def __init__(
        self,
        function: Callable[P, R],
        *,
        directory: Path | None,
        version: str,
        ignore: tuple[str, ...],
        backend: Backend = DEFAULT_BACKEND,
    ) -> None:
        signature, namespace = _validate_target(function)
        unknown = [name for name in ignore if name not in signature.parameters]
        if unknown:
            raise ValueError(
                f"ignored parameter(s) not in signature {signature}: {', '.join(repr(n) for n in unknown)}"
            )
        functools.update_wrapper(self, function)
        self._function = function
        self._signature = signature
        if directory is None:
            self._namespace = CacheNamespace(
                _DEFAULT_ROOT, version, backend, name=namespace
            )
        else:
            self._namespace = CacheNamespace(directory, version, backend)
        self._label = namespace
        self._ignore = frozenset(ignore)

    def __repr__(self) -> str:
        namespace = self._namespace
        return (
            f"<CachedFunction {self._label} "
            f"version={namespace.version!r} directory={str(namespace.directory)!r}>"
        )

    def _entry(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> CacheEntry:
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if self._ignore:
            arguments = {
                name: value
                for name, value in bound.arguments.items()
                if name not in self._ignore
            }
        else:
            arguments = bound.arguments
        return self._namespace.entry(arguments)

    def _compute_and_store(
        self,
        entry: CacheEntry,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> R:
        result = self._function(*args, **kwargs)
        entry.store(result)
        return result

    def __call__(self, /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Load and verify a cached result, or compute and atomically publish on a miss.

        Parameters
        ----------
        *args
            Positional arguments forwarded to the wrapped function.
        **kwargs
            Keyword arguments forwarded to the wrapped function.

        Returns
        -------
        R
            The restored cached result on a hit, or the newly computed result on
            a miss.

        Raises
        ------
        TypeError
            If ``*args`` and ``**kwargs`` do not match the wrapped function's
            signature.
        ValueTypeError
            If a hashed argument, the computed result, or a restored JAX array
            (for example 64-bit dtypes without X64 enabled) is unsupported.
        StorageFormatError
            If an existing cache entry is unreadable, malformed, uses an
            unsupported format version, or is reached through a symbolic link
            at the namespace, version, or entry path.
        DigestMismatchError
            If an existing entry's stored ``argument_digest`` or
            ``result_digest`` disagrees with the requested call or payload.
        OSError
            If reading or writing the cache entry fails with an OS-level error
            (such as permission denied or a directory at the entry path).
        """
        entry = self._entry(args, kwargs)
        found, result = entry.load()
        if found:
            return result
        return self._compute_and_store(entry, args, kwargs)

    def refresh(self, /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Always compute and atomically replace only this entry on success.

        Sibling entries are unaffected. If the wrapped function raises or
        returns an unsupported value, any existing entry on disk is preserved
        unchanged.

        Parameters
        ----------
        *args
            Positional arguments forwarded to the wrapped function.
        **kwargs
            Keyword arguments forwarded to the wrapped function.

        Returns
        -------
        R
            The newly computed result.

        Raises
        ------
        TypeError
            If ``*args`` and ``**kwargs`` do not match the wrapped function's
            signature.
        ValueTypeError
            If a hashed argument or the computed result cannot be serialized.
        StorageFormatError
            If the namespace, version, or entry is a symbolic link or the entry
            is a special file.
        """
        entry = self._entry(args, kwargs)
        entry.check()
        return self._compute_and_store(entry, args, kwargs)

    def exists(self, /, *args: P.args, **kwargs: P.kwargs) -> bool:
        """Check for a regular entry file without reading or validating its contents.

        Does not execute the wrapped function or create cache directories.

        Parameters
        ----------
        *args
            Positional arguments matching the wrapped function's signature.
        **kwargs
            Keyword arguments matching the wrapped function's signature.

        Returns
        -------
        bool
            ``True`` if a regular file exists at the entry path, ``False``
            otherwise.

        Raises
        ------
        TypeError
            If ``*args`` and ``**kwargs`` do not match the wrapped function's
            signature.
        ValueTypeError
            If any non-ignored argument cannot be hashed.
        StorageFormatError
            If the namespace, version, or entry is a symbolic link or the entry
            is a special file.
        """
        return self._entry(args, kwargs).exists()

    def path(self, /, *args: P.args, **kwargs: P.kwargs) -> Path:
        """Derive the entry path without filesystem access or execution.

        Parameters
        ----------
        *args
            Positional arguments matching the wrapped function's signature.
        **kwargs
            Keyword arguments matching the wrapped function's signature.

        Returns
        -------
        pathlib.Path
            With the default backend, a path of the form
            ``<directory>/<version>/<call-sha256>.zip``. Without an explicit
            ``directory``, ``<directory>`` is ``.stashed/<module>.<qualname>``.

        Raises
        ------
        TypeError
            If ``*args`` and ``**kwargs`` do not match the wrapped function's
            signature.
        ValueTypeError
            If any non-ignored argument cannot be hashed.
        """
        return self._entry(args, kwargs).path

    def invalidate(self, /, *args: P.args, **kwargs: P.kwargs) -> bool:
        """Remove the entry for the supplied call without opening it.

        Parameters
        ----------
        *args
            Positional arguments matching the wrapped function's signature.
        **kwargs
            Keyword arguments matching the wrapped function's signature.

        Returns
        -------
        bool
            ``True`` if the entry was removed, or ``False`` if it was absent.

        Raises
        ------
        TypeError
            If ``*args`` and ``**kwargs`` do not match the wrapped function's
            signature.
        ValueTypeError
            If any non-ignored argument cannot be hashed.
        StorageFormatError
            If the cache path traverses a symbolic link or the entry is a
            special file.
        IsADirectoryError
            If the entry path is a directory.
        """
        return self._entry(args, kwargs).invalidate()

    def cache_info(self) -> CacheInfo:
        """Count entry files and sum their sizes for the current version.

        Counts only regular files matching ``<64-hex><backend suffix>``. File contents are
        not read or validated. An absent version directory has zero entries
        and zero bytes.

        Raises
        ------
        StorageFormatError
            If the version path or a default namespace directory is a symbolic
            link, or the version path is not a directory or resolves outside
            the cache directory.
        """
        return self._namespace.info()

    def clear(self) -> None:
        """Remove only stashed entry files for this function's current version.

        Deletes only regular files matching ``<64-hex><backend suffix>`` inside
        ``<directory>/<version>``. Other versions, subdirectories, symbolic
        links, and unrelated files are left untouched. Functions that share the
        same explicit directory and version share these entries, so clearing
        one clears both. Calling ``clear()`` when the version directory does not
        exist is a no-op.

        Raises
        ------
        StorageFormatError
            If the version path or a default namespace directory is a symbolic
            link, or the version path is not a directory or resolves outside
            the cache directory.
        """
        self._namespace.clear()


class _CacheDecorator(Protocol):
    def __call__[**P, R](self, function: Callable[P, R], /) -> CachedFunction[P, R]: ...


@overload
def cache[**P, R](
    function: Callable[P, R],
    /,
    *,
    directory: PathLike | None = None,
    version: str = "1",
    ignore: Iterable[str] = (),
    backend: Backend = DEFAULT_BACKEND,
) -> CachedFunction[P, R]: ...


@overload
def cache(
    function: None = None,
    /,
    *,
    directory: PathLike | None = None,
    version: str = "1",
    ignore: Iterable[str] = (),
    backend: Backend = DEFAULT_BACKEND,
) -> _CacheDecorator: ...


def cache(
    function: Callable[..., Any] | None = None,
    /,
    *,
    directory: PathLike | None = None,
    version: str = "1",
    ignore: Iterable[str] = (),
    backend: Backend = DEFAULT_BACKEND,
) -> CachedFunction[Any, Any] | _CacheDecorator:
    """Persistently memoize a deterministic synchronous Python function on disk.

    Supports bare decoration (``@stashed.cache``), configured decoration
    (``@stashed.cache(...)``), and wrapping an existing callable
    (``stashed.cache(f, ...)``). By default entries are ZIP files under
    ``<directory>/<version>/<call-sha256>.zip``.

    Parameters
    ----------
    function : callable, optional
        Synchronous Python function to wrap. When omitted, returns a reusable
        decorator configured with the supplied options.
    directory : str or os.PathLike[str], optional
        Directory that identifies one computation. Entries are stored directly
        under ``<directory>/<version>``, so moving or renaming the function
        keeps its cache. Give each independent computation its own directory:
        functions sharing a directory and version share entries. When omitted,
        defaults to ``.stashed/<module>.<qualname>``.
    version : str, default "1"
        Explicit computation revision, restricted to a single safe path
        component matching ``[A-Za-z0-9_][A-Za-z0-9._-]*``. Bump this whenever
        the function's implementation or external inputs change. Neither the
        directory nor the version is part of the call digest.
    ignore : iterable of str, default ()
        Parameter names excluded from the cache key. Ignored arguments are
        still validated against the function signature and forwarded to the
        wrapped function on cache misses.
    backend : Backend, optional
        Result storage implementation. Defaults to PickleZipBackend().
        Only load pickles from trusted directories. Loading can execute code.
        The backend does not change how arguments are hashed.

    Returns
    -------
    CachedFunction or callable
        A :class:`CachedFunction` when ``function`` is provided, or a decorator
        returning a :class:`CachedFunction` when ``function`` is ``None``.

    Raises
    ------
    TypeError
        If ``directory`` is not path-like, ``version`` is not a ``str``,
        ``ignore`` is a ``str``/``bytes`` or contains non-string names, or
        ``function`` is not a supported synchronous Python function (lambdas,
        generators, async functions, classes, callable instances, bound methods,
        built-ins, ``functools.partial``, and already-wrapped
        :class:`CachedFunction` instances are rejected).
    ValueError
        If ``directory`` is empty or contains NUL bytes, ``version`` is not a
        safe single path component, any name in ``ignore`` is missing from the
        function's signature, or ``function`` lacks a safe, stable
        ``__module__`` and ``__qualname__``.

    Examples
    --------
    >>> import numpy as np
    >>> import stashed
    >>> @stashed.cache(directory="results/scale", version="1", ignore=("verbose",))
    ... def scale(x: np.ndarray, factor: float = 2.0, *, verbose: bool = False):
    ...     return x * factor
    """
    root = None if directory is None else _validate_directory(directory)
    ver = _validate_version(version)
    ignored = _normalize_ignore(ignore)

    def decorate[**P, R](target: Callable[P, R], /) -> CachedFunction[P, R]:
        return CachedFunction(
            target, directory=root, version=ver, ignore=ignored, backend=backend
        )

    return decorate if function is None else decorate(function)
