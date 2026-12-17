import stashed
from stashed import __version__


def test_version_and_exports() -> None:
    assert __version__ == "0.5.0"
    assert set(stashed.__all__) == {
        "Backend",
        "CacheFileNotFoundError",
        "CachedFunction",
        "CacheInfo",
        "DigestMismatchError",
        "HDF5Backend",
        "PickleZipBackend",
        "StorageFormatError",
        "StashedError",
        "ValueTypeError",
        "__version__",
        "cache",
    }
