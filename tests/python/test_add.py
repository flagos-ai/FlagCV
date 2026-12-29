# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify add output, destination alias and input preservation."""

from functools import partial

import pytest

from tests.python.common.correctness import poison_output
from tests.python.common.tolerance import (
    assert_bitwise_equal,
    assert_exact,
    assert_float32_arithmetic_regression,
    assert_output_close,
)
from reference import get_reference
from workloads.add import (
    CORRECTNESS_CASES,
    FP32_REGRESSION,
    SATURATION_CASE,
    case_id,
    make_inputs,
)


@pytest.mark.add
@pytest.mark.parametrize(
    ("shape", "dtype", "fixed_inputs"),
    [pytest.param(*case, id=case_id(case)) for case in CORRECTNESS_CASES],
)
def test_add(shape, dtype, fixed_inputs, candidate, native_reference, pytestconfig):
    import torch

    device = pytestconfig.getoption("device")
    case = (shape, dtype, fixed_inputs)
    inputs = partial(make_inputs, case, device)

    if candidate.source == "dummy":
        pytestconfig._evaluation.run_probe(
            candidate, inputs, pytestconfig._evaluation.active
        )
        return

    a, b, dst = inputs()
    a_before, b_before = a.clone(), b.clone()
    reference = get_reference("add", device)
    expected = reference(a_before, b_before, torch.empty_like(dst))
    if case == SATURATION_CASE:
        assert_exact(expected, dst.new_tensor([[255, 3, 255]]))
    if native_reference is not None:
        native_dst = torch.empty_like(dst)
        native_reference(a_before.clone(), b_before.clone(), native_dst)
        assert_output_close(native_dst, expected)

    poison_output(dst, expected)
    assert candidate(a, b, dst) is dst
    assert_output_close(dst, expected)
    if case == FP32_REGRESSION or (dtype == "float32" and shape == (64, 64)):
        assert_float32_arithmetic_regression(dst, expected)
    assert_bitwise_equal(a, a_before)
    assert_bitwise_equal(b, b_before)
