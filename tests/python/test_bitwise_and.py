# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify the single-channel OpenCV-compatible bitwise_and profile."""

from functools import partial

import pytest

from tests.python.common.correctness import check
from tests.python.common.tolerance import assert_bitwise_equal
from workloads.bitwise_and import CORRECTNESS_CASES, OP_NAME, case_id, make_inputs


@pytest.mark.bitwise_and
@pytest.mark.parametrize(
    ("shape", "dtype", "fixed_inputs"),
    [pytest.param(*case, id=case_id(case)) for case in CORRECTNESS_CASES],
)
def test_bitwise_and(
    shape, dtype, fixed_inputs, candidate, native_reference, pytestconfig
):
    case = (shape, dtype, fixed_inputs)
    check(
        OP_NAME,
        partial(make_inputs, case),
        candidate,
        native_reference,
        pytestconfig,
        source_count=2,
        assert_output=assert_bitwise_equal,
    )
