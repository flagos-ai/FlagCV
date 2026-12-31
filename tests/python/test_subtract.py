# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify the single-channel OpenCV-compatible subtract profile."""

from functools import partial

import pytest

from tests.python.common.correctness import check
from tests.python.common.tolerance import (
    assert_float32_arithmetic_regression,
    assert_output_close,
)
from workloads.subtract import (
    CORRECTNESS_CASES,
    FP32_REGRESSION,
    OP_NAME,
    case_id,
    make_inputs,
)


@pytest.mark.subtract
@pytest.mark.parametrize(
    ("shape", "dtype", "fixed_inputs"),
    [pytest.param(*case, id=case_id(case)) for case in CORRECTNESS_CASES],
)
def test_subtract(
    shape, dtype, fixed_inputs, candidate, native_reference, pytestconfig
):
    case = (shape, dtype, fixed_inputs)
    compare = (
        assert_float32_arithmetic_regression
        if case == FP32_REGRESSION
        else assert_output_close
    )
    check(
        OP_NAME,
        partial(make_inputs, case),
        candidate,
        native_reference,
        pytestconfig,
        source_count=2,
        assert_output=compare,
    )
