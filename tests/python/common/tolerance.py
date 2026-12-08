# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FlagCV numerical comparison rules for Python operator tests."""

import json
from pathlib import Path

with (Path(__file__).resolve().parents[3] / "reference/tolerance.json").open(
    encoding="utf-8"
) as policy_file:
    MAX_ABSOLUTE_ERROR = json.load(policy_file)["max_absolute_error"]


def assert_exact(actual, expected):
    """Require exact element values."""
    import torch

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def assert_bitwise_equal(actual, expected):
    """Compare the underlying bytes, including the sign of floating-point zero."""
    import torch

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert_exact(
        actual.contiguous().reshape(-1).view(torch.uint8),
        expected.contiguous().reshape(-1).view(torch.uint8),
    )


def assert_absolute_close(actual, expected):
    """Require absolute error below the shared limit; no relative tolerance."""
    import torch

    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    actual, expected = actual.double(), expected.double()
    identical = (actual == expected) | (torch.isnan(actual) & torch.isnan(expected))
    difference = (actual - expected).abs()
    assert torch.all(
        identical | (difference < MAX_ABSOLUTE_ERROR)
    ), "Floating output exceeds absolute error limit"
