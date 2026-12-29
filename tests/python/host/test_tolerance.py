# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the documented comparison boundaries for FlagCV operator tests."""

import pytest

from tests.python.common.tolerance import (
    assert_bitwise_equal,
    assert_one_lsb,
    array_matches,
    assert_float32_arithmetic_regression,
    assert_output_close,
)


def test_bitwise_equality_preserves_signed_zero():
    torch = pytest.importorskip("torch")
    negative_zero = torch.tensor([-0.0], dtype=torch.float32)
    assert_bitwise_equal(negative_zero, negative_zero.clone())
    with pytest.raises(AssertionError):
        assert_bitwise_equal(negative_zero, torch.zeros_like(negative_zero))


def test_one_lsb_accepts_one_level_without_wraparound():
    torch = pytest.importorskip("torch")
    expected = torch.tensor([0, 128, 255], dtype=torch.uint8)
    assert_one_lsb(torch.tensor([1, 127, 254], dtype=torch.uint8), expected)
    with pytest.raises(AssertionError):
        assert_one_lsb(torch.tensor([255, 128, 0], dtype=torch.uint8), expected)
    with pytest.raises(AssertionError):
        assert_one_lsb(torch.tensor([0, 130, 255], dtype=torch.uint8), expected)


@pytest.mark.parametrize(
    "dtype, epsilon", [("float16", 1e-4), ("float32", 1e-4), ("float64", 4e-12)]
)
def test_floating_policy_by_output_dtype(dtype, epsilon):
    torch = pytest.importorskip("torch")
    values = [0.0, 1024.0, float("nan"), float("inf"), -float("inf")]
    expected = torch.tensor(values, dtype=getattr(torch, dtype))
    actual = expected.clone()
    actual[0] = epsilon / 2
    if dtype != "float16":
        actual[1] += 1024 * epsilon / 2
    assert_output_close(actual, expected)
    assert array_matches(actual.numpy(), expected.numpy())

    for index, value in ((0, epsilon * 2), (1, 1024 * (1 + epsilon * 10)),
                         (2, 0), (3, -float("inf")), (4, 0)):
        wrong = actual.clone()
        wrong[index] = value
        with pytest.raises(AssertionError):
            assert_output_close(wrong, expected)
        assert not array_matches(wrong.numpy(), expected.numpy())


def test_integer_and_bitwise_policy():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    expected = torch.tensor([32, 255], dtype=torch.uint8)
    wrong = torch.tensor([32, 254], dtype=torch.uint8)
    with pytest.raises(AssertionError):
        assert_output_close(wrong, expected)
    assert not array_matches(wrong.numpy(), expected.numpy())

    actual = np.array([0x80000000, 0x7fc00042], dtype=np.uint32).view(np.float32)
    reference = np.array([0, 0x7fc00000], dtype=np.uint32).view(np.float32)
    assert array_matches(actual, reference)
    assert not array_matches(actual, reference, bitwise=True)


def test_directed_fp32_arithmetic_threshold():
    torch = pytest.importorskip("torch")
    actual = torch.tensor([1.00002, 0.000001])
    expected = torch.tensor([1.0, 0.0])
    assert_output_close(actual, expected)
    with pytest.raises(AssertionError):
        assert_float32_arithmetic_regression(actual, expected)
