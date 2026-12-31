# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
from benchmark.python.runner import run
from workloads.bitwise_or import OP_NAME, make_inputs


@pytest.mark.bitwise_or
def test_bitwise_or_benchmark(request, pytestconfig):
    run(request, pytestconfig, op_name=OP_NAME, make_inputs=make_inputs)
