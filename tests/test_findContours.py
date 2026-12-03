# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from helpers.correctness import check
from reference._extended import check_contours
from workloads.extended import cases, make_inputs


@pytest.mark.findContours
@pytest.mark.parametrize("case", [case for case in cases("findContours") if case[2:4] == (32, 32)])
def test_findContours(case, candidate, native_reference, pytestconfig):
    def compare(actual, expected):
        check_contours(actual, expected, case[2:4])

    check("findContours", lambda device: make_inputs(case, device),
          candidate, native_reference, pytestconfig, source_count=1, assert_output=compare)
