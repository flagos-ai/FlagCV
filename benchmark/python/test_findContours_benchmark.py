# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optest Core benchmark for findContours."""

import pytest

from benchmark.python.runner import run
from workloads.extended import make_inputs


@pytest.mark.findContours
def test_findContours_benchmark(request, pytestconfig):
    run(request, pytestconfig, op_name="findContours", make_inputs=make_inputs)
