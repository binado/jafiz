import thunk
from thunk import __version__


def test_version_and_exports() -> None:
    assert __version__ == "0.2.0"
    assert set(thunk.__all__) == {
        "CachedFunction",
        "CacheInfo",
        "DigestMismatchError",
        "StorageFormatError",
        "ThunkError",
        "ValueTypeError",
        "__version__",
        "cache",
    }
