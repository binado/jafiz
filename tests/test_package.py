import jafiz
from jafiz import __version__


def test_version_and_exports() -> None:
    assert __version__ == "0.4.0"
    assert set(jafiz.__all__) == {
        "Backend",
        "CacheFileNotFoundError",
        "CachedFunction",
        "CacheInfo",
        "DigestMismatchError",
        "HDF5Backend",
        "PickleZipBackend",
        "StorageFormatError",
        "JafizError",
        "ValueTypeError",
        "__version__",
        "cache",
    }
