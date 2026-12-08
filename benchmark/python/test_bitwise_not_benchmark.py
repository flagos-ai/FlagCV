# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark bitwise_not through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.bitwise_not
def test_bitwise_not_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "bitwise_not")
