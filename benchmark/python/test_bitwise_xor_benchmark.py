# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""List and time the bitwise_xor Core workloads."""

import pytest
from benchmark.python.runner import run
from workloads.bitwise_xor import OP_NAME, make_inputs


@pytest.mark.bitwise_xor
def test_bitwise_xor_benchmark(request, pytestconfig):
    run(request, pytestconfig, op_name=OP_NAME, make_inputs=make_inputs)
