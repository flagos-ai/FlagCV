# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optest Core benchmark for inRange."""

import pytest

from benchmark.python.runner import run
from workloads.extended import make_inputs


@pytest.mark.inRange
def test_inRange_benchmark(request, pytestconfig):
    run(request, pytestconfig, op_name="inRange", make_inputs=make_inputs)
