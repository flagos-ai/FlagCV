# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.python.common.correctness import check
from tests.python.common.tolerance import assert_exact
from workloads.extended import cases, make_inputs


@pytest.mark.inRange
@pytest.mark.parametrize(
    "case", [case for case in cases("inRange") if case[2:4] == (224, 224)]
)
def test_inRange(case, candidate, native_reference, pytestconfig):
    check(
        "inRange",
        lambda device: make_inputs(case, device),
        candidate,
        native_reference,
        pytestconfig,
        source_count=1,
        assert_output=assert_exact,
    )
