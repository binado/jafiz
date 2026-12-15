import thunk
from thunk import __version__


def test_version_and_exports() -> None:
    assert __version__ == "0.3.0"
    assert set(thunk.__all__) == {
        "Backend",
        "CacheFileNotFoundError",
        "CachedFunction",
        "CacheInfo",
        "DigestMismatchError",
        "HDF5Backend",
        "PickleZipBackend",
        "StorageFormatError",
        "ThunkError",
        "ValueTypeError",
        "__version__",
        "cache",
    }
