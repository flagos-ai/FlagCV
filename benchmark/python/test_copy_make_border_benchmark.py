# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark copy_make_border through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.copy_make_border
def test_copy_make_border_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "copy_make_border")
