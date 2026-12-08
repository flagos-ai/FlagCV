# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check exact integer/bitwise and strict absolute floating comparison limits."""

import pytest

from tests.python.common.tolerance import assert_absolute_close, assert_bitwise_equal


def test_bitwise_equality_preserves_signed_zero():
    torch = pytest.importorskip("torch")
    negative_zero = torch.tensor([-0.0], dtype=torch.float32)
    assert_bitwise_equal(negative_zero, negative_zero.clone())
    with pytest.raises(AssertionError):
        assert_bitwise_equal(negative_zero, torch.zeros_like(negative_zero))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16"])
def test_integer_one_bit_error_is_rejected(dtype):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype)
    expected = torch.tensor([0, 128, 255], dtype=dtype)
    with pytest.raises(AssertionError):
        assert_bitwise_equal(torch.tensor([1, 128, 255], dtype=dtype), expected)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_absolute_limit_near_zero_and_at_large_values(dtype):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype)
    expected = torch.tensor([0.0, 100.0], dtype=dtype)
    assert_absolute_close(torch.tensor([0.00005, 100.0], dtype=dtype), expected)
    with pytest.raises(AssertionError):
        assert_absolute_close(torch.tensor([0.0002, 100.0], dtype=dtype), expected)
    with pytest.raises(AssertionError):
        assert_absolute_close(torch.tensor([0.0, 100.125], dtype=dtype), expected)


def test_limit_is_strict_and_nonfinite_mismatch_is_rejected():
    torch = pytest.importorskip("torch")
    zero = torch.zeros(1, dtype=torch.float64)
    for value in (0.0001, float("nan"), float("inf")):
        with pytest.raises(AssertionError):
            assert_absolute_close(torch.tensor([value], dtype=torch.float64), zero)
