# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from benchmark.python.runner import run
from workloads.subtract import OP_NAME, make_inputs


@pytest.mark.subtract
def test_subtract_benchmark(request, pytestconfig):
    run(
        request,
        pytestconfig,
        op_name=OP_NAME,
        make_inputs=make_inputs,
    )
