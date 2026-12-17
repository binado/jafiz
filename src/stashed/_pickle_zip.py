"""Single-member ZIP storage for trusted pickle results."""

import pickle
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_STORED, BadZipFile, ZipFile

from ._errors import (
    CacheFileNotFoundError,
    DigestMismatchError,
    StorageFormatError,
    ValueTypeError,
)

# Keep the on-disk format readable across the package rename.
_COMMENT_PREFIX = b"thunk-pickle-zip-v1:"
_RESULT_MEMBER = "result.pkl"


class PickleZipBackend:
    """Store picklable results in one uncompressed ZIP member.

    Pickle can execute arbitrary code on load. Use this backend only with
    trusted cache directories and keep result classes importable on cache hits.
    """

    suffix = ".zip"

    def validate_result(self, result: Any, /) -> None:
        """Defer the picklability check until writing."""

    def write_entry(self, path: Path, result: Any, argument_digest: str, /) -> None:
        with ZipFile(path, "w", compression=ZIP_STORED) as archive:
            archive.comment = _COMMENT_PREFIX + argument_digest.encode("ascii")
            with archive.open(_RESULT_MEMBER, "w", force_zip64=True) as stream:
                try:
                    pickle.dump(result, stream, protocol=5)
                except (pickle.PicklingError, AttributeError, TypeError) as exc:
                    raise ValueTypeError(
                        f"{path}: result: cannot pickle value: {exc}"
                    ) from exc

    def read_entry(self, path: Path, expected_argument_digest: str, /) -> Any:
        try:
            archive = ZipFile(path)
        except FileNotFoundError as exc:
            raise CacheFileNotFoundError(f"{path}: no cache entry file") from exc
        except BadZipFile as exc:
            raise StorageFormatError(
                f"{path}: unreadable pickle ZIP entry: {exc}"
            ) from exc

        with archive:
            if not archive.comment.startswith(_COMMENT_PREFIX):
                raise StorageFormatError(f"{path}: unsupported pickle ZIP format")
            if archive.comment != _COMMENT_PREFIX + expected_argument_digest.encode(
                "ascii"
            ):
                raise DigestMismatchError(f"{path}: argument_digest mismatch")
            members = archive.infolist()
            if (
                len(members) != 1
                or members[0].filename != _RESULT_MEMBER
                or members[0].compress_type != ZIP_STORED
            ):
                raise StorageFormatError(f"{path}: invalid pickle ZIP member")
            try:
                # Verify the entire member's CRC before any restore hooks run.
                stream = BytesIO(archive.read(members[0]))
            except (BadZipFile, EOFError, RuntimeError) as exc:
                raise StorageFormatError(
                    f"{path}: unreadable pickle ZIP entry: {exc}"
                ) from exc

        try:
            result = pickle.load(stream)
        except (
            pickle.UnpicklingError,
            EOFError,
            OverflowError,
            FileNotFoundError,
        ) as exc:
            raise StorageFormatError(
                f"{path}: unreadable pickle ZIP entry: {exc}"
            ) from exc
        if stream.read(1):
            raise StorageFormatError(f"{path}: trailing data after ZIP pickle")
        return result
