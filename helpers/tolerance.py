"""FlagCV numerical comparison rules for Python operator tests."""

import json
from pathlib import Path

with Path(__file__).with_suffix(".json").open(encoding="utf-8") as policy_file:
    _TOLERANCE = json.load(policy_file)


def assert_exact(actual, expected):
    """Require exact element values."""
    import torch

    torch.testing.assert_close(actual, expected, **_TOLERANCE["exact"])


def assert_bitwise_equal(actual, expected):
    """Compare the underlying bytes, including the sign of floating-point zero."""
    import torch

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert_exact(
        actual.contiguous().reshape(-1).view(torch.uint8),
        expected.contiguous().reshape(-1).view(torch.uint8),
    )


def assert_one_lsb(actual, expected):
    """Allow one integer level of absolute error for uint8 outputs."""
    import torch

    assert actual.dtype == expected.dtype == torch.uint8
    torch.testing.assert_close(actual, expected, **_TOLERANCE["one_lsb"])


def _floating_matches(actual, expected, epsilon, array_module):
    finite = array_module.isfinite(expected) & array_module.isfinite(actual)
    a, b = actual[finite], expected[finite]
    return (
        bool((abs(a - b) <= epsilon * abs(b).clip(1, None)).all())
        and bool(((actual == expected) | (array_module.isnan(actual) & array_module.isnan(expected)))[
            ~finite
        ].all())
    )


def assert_output_close(actual, expected):
    """Compare tensors using the output dtype and the common numerical policy."""
    import torch

    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert actual.device == expected.device, (actual.device, expected.device)
    if not expected.is_floating_point():
        assert_exact(actual, expected)
        return
    epsilon = _TOLERANCE["floating"][str(expected.dtype).removeprefix("torch.")]
    assert _floating_matches(actual.double(), expected.double(), epsilon, torch), (
        f"Floating-point output differs from the reference ({expected.dtype}, epsilon={epsilon})"
    )


def assert_extrema_equal(actual, expected):
    """Check exact output bits outside NaNs, including the sign of zero."""
    if expected.dtype.is_floating_point:
        nan = expected.isnan()
        assert_bitwise_equal(actual.isnan(), nan)
        actual = actual.masked_fill(nan, 0)
        expected = expected.masked_fill(nan, 0)
    assert_bitwise_equal(actual, expected)


def benchmark_comparison(op_name):
    """Select the output check shared by timing and native baseline recipes."""
    if op_name in ("max", "min"):
        return assert_extrema_equal
    if op_name in ("bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not", "flip"):
        return assert_bitwise_equal
    return assert_output_close


def array_matches(actual, expected, *, bitwise=False):
    """Apply the same policy to NumPy arrays returned by the installed verifier."""
    import numpy as np

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if bitwise:
        return np.array_equal(actual.ravel().view(np.uint8), expected.ravel().view(np.uint8))
    if expected.dtype.kind != "f":
        return np.array_equal(actual, expected)
    epsilon = _TOLERANCE["floating"][expected.dtype.name]
    with np.errstate(over="ignore"):
        return _floating_matches(actual.astype(np.float64, copy=False),
                                 expected.astype(np.float64, copy=False), epsilon, np)


def assert_float32_arithmetic_regression(actual, expected):
    """Retain the original FP32 bound for directed arithmetic fixtures."""
    import torch

    assert actual.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(actual, expected, equal_nan=True,
                               **_TOLERANCE["float32_arithmetic_regression"])
