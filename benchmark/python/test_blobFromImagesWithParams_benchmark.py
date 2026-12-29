# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optest Core benchmark for blobFromImagesWithParams."""

import pytest

from benchmark.python.runner import run
from workloads.extended import make_inputs


@pytest.mark.blobFromImagesWithParams
def test_blobFromImagesWithParams_benchmark(request, pytestconfig):
    run(
        request,
        pytestconfig,
        op_name="blobFromImagesWithParams",
        make_inputs=make_inputs,
    )
