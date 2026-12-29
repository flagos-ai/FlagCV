# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check bitwise_or values, destination aliasing, and input preservation."""

from functools import partial

import pytest
from tests.python.common.correctness import check, check_bitwise_call
from tests.python.common.tolerance import assert_bitwise_equal
from workloads.bitwise_or import CORRECTNESS_CASES, OP_NAME, make_inputs


@pytest.mark.bitwise_or
@pytest.mark.parametrize("case", CORRECTNESS_CASES, ids=lambda case: case.id)
def test_bitwise_or(case, candidate, native_reference, pytestconfig):
    check(
        OP_NAME,
        partial(make_inputs, case),
        candidate,
        native_reference,
        pytestconfig,
        source_count=2,
        assert_output=assert_bitwise_equal,
        check_call=check_bitwise_call,
    )
