import math
from dataclasses import InitVar, dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
import pytest

import stashed
from stashed._digest import digest_arguments, digest_value
from stashed._values import validate_result


@dataclass
class Inner:
    a: np.ndarray
    tags: list[str]


@dataclass
class Outer:
    inner: Inner
    opt: Inner | None = None


@dataclass
class WithDerived:
    x: int
    scale: InitVar[int] = 2
    derived: int = field(init=False)

    def __post_init__(self, scale: int) -> None:
        self.derived = self.x * scale


@dataclass
class UnsetField:
    x: int
    missing: int = field(init=False)


@dataclass
class MirrorA:
    x: int


@dataclass
class MirrorB:
    x: int


class Color(IntEnum):
    RED = 1


class Float64Subclass(np.float64):
    pass


def test_scalar_and_container_type_separation() -> None:
    values: list[Any] = [
        None,
        False,
        True,
        0,
        1,
        -1,
        127,
        128,
        -127,
        -128,
        10**100,
        0.0,
        -0.0,
        1.0,
        math.inf,
        -math.inf,
        math.nan,
        "",
        "0",
        "1",
        "True",
        "None",
        "NaN",
        [],
        (),
        {},
        [1, 2],
        (1, 2),
        np.array([1, 2]),
        np.array(1, dtype=np.int32),
        np.bool_(True),
        np.int32(1),
        np.int64(1),
        np.uint64(1),
        np.float32(1),
        np.float64(1),
        np.longdouble(1),
        np.complex64(1),
        np.complex128(1),
        MirrorA(1),
        MirrorB(1),
        {"x": 1},
    ]
    digests = [digest_value(v, allow_dataclass=True) for v in values]
    assert len(set(digests)) == len(values)


def test_nan_canonicalization_and_signed_zero() -> None:
    assert digest_value(float("nan")) == digest_value(float("-nan"))
    assert digest_value(0.0) != digest_value(-0.0)


def test_numpy_scalar_digest_preserves_precision() -> None:
    one = np.longdouble(1)
    adjacent = np.nextafter(one, np.longdouble(2))
    validate_result({"x": [one, adjacent]})
    assert digest_arguments({"x": one}) == digest_arguments({"x": np.longdouble(1)})
    assert digest_arguments({"x": one}) != digest_arguments({"x": adjacent})
    assert digest_value(np.float32(0.0)) != digest_value(np.float32(-0.0))


def test_container_boundaries_prevent_collisions() -> None:
    pairs = [
        ([[1, 2], [3]], [[1], [2, 3]]),
        ([1, 2, 3], [[1, 2, 3]]),
        (("a", "b"), ("ab",)),
        ({"ab": "c"}, {"a": "bc"}),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ({"a": {"b": 1}}, {"a": {}, "b": 1}),
    ]
    for left, right in pairs:
        assert digest_value(left) != digest_value(right)


def test_numpy_array_normalization_and_discrimination() -> None:
    x = np.arange(6, dtype=np.int32).reshape(2, 3)
    base = digest_value(x)

    # Equivalent layouts and endianness produce the same digest.
    assert digest_value(np.asfortranarray(x)) == base
    assert digest_value(x.astype(">i4")) == base
    strided = np.arange(12, dtype=np.int32).reshape(2, 6)[:, ::2]
    assert digest_value(strided) == digest_value(strided.copy())

    u = np.array(["ab", "日本", ""], dtype="<U2")
    assert digest_value(u) == digest_value(u.astype(">U2"))

    # Different dtype, shape, or element values produce different digests.
    assert digest_value(x.astype(np.int64)) != base
    assert digest_value(x.astype(np.float32)) != base
    assert digest_value(x.reshape(3, 2)) != base
    assert digest_value(x + 1) != base

    # 0-d and 0-size arrays are distinct from each other and from scalars.
    assert digest_value(np.array(5.0)) != digest_value(5.0)
    assert digest_value(np.zeros((0, 3))) != digest_value(np.zeros((3, 0)))

    # In-place mutation changes the digest on the next call.
    x[0, 0] = 99
    assert digest_value(x) != base


def test_dataclass_inputs_and_derived_fields() -> None:
    a = WithDerived(3, scale=2)
    b = WithDerived(3, scale=5)
    assert digest_value(a, allow_dataclass=True) != digest_value(
        b, allow_dataclass=True
    )
    assert digest_value(WithDerived(3, scale=2), allow_dataclass=True) == digest_value(
        a, allow_dataclass=True
    )
    with pytest.raises(stashed.ValueTypeError, match=r"x\.missing:.*unset"):
        digest_arguments({"x": UnsetField(1)})
    with pytest.raises(stashed.ValueTypeError, match=r"result:.*dataclass"):
        digest_value(MirrorA(1), allow_dataclass=False)
    with pytest.raises(
        stashed.ValueTypeError, match=r"x:.*unsupported value type type"
    ):
        digest_arguments({"x": MirrorA})


def test_shared_dag_references_allowed_and_cycles_rejected() -> None:
    shared = [1, 2]
    assert digest_value([shared, shared]) == digest_value([[1, 2], [1, 2]])

    cycle_list: list[Any] = []
    cycle_list.append({"again": cycle_list})
    with pytest.raises(stashed.ValueTypeError, match=r"x\[0\]\['again'\]:.*cycle"):
        digest_arguments({"x": cycle_list})

    @dataclass
    class Node:
        next: Any = None

    n = Node()
    n.next = n
    with pytest.raises(stashed.ValueTypeError, match=r"x\.next:.*cycle"):
        digest_arguments({"x": n})


@pytest.mark.parametrize(
    "bad",
    [
        object(),
        {1: "a"},
        b"bytes",
        {1, 2},
        Color.RED,
        "\ud800",
        {"\ud800": 1},
        np.array([1, "a"], dtype=object),
        np.array(["2026-01-01"], dtype="datetime64[D]"),
        np.ma.masked_array([1, 2], mask=[True, False]),
        np.datetime64("2026-01-01"),
        np.str_("text"),
        np.bytes_(b"bytes"),
        Float64Subclass(1),
    ],
)
def test_unsupported_values_rejected_with_path(bad: Any) -> None:
    with pytest.raises(stashed.ValueTypeError, match=r"x"):
        digest_arguments({"x": bad})
    with pytest.raises(stashed.ValueTypeError, match=r"result"):
        validate_result(bad)


def test_nested_error_path_and_validate_result() -> None:
    nested = Outer(Inner(np.zeros(2), ["a", object()]))  # ty: ignore[invalid-argument-type]
    with pytest.raises(stashed.ValueTypeError, match=r"x\.inner\.tags\[1\]"):
        digest_arguments({"x": nested})

    validate_result({"ok": [1, (None, True, 2.5, "s"), np.zeros(2)]})
    with pytest.raises(
        stashed.ValueTypeError, match=r"result\['bad'\]\[0\]:.*dataclass"
    ):
        validate_result({"bad": [MirrorA(1)]})
    with pytest.raises(stashed.ValueTypeError, match=r"result\['bad'\]:.*unsupported"):
        validate_result({"bad": object()})
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(stashed.ValueTypeError, match=r"result\['self'\]:.*cycle"):
        validate_result(cyclic)
